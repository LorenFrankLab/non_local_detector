"""Saving and loading of detectors and their results.

``_DetectorBase`` inherits ``save_model``, ``load_model``, ``save_results``
and ``load_results`` from ``_PersistenceMixin``. ``_ModelUnpickler`` loads
detectors pickled by earlier versions, and ``_upgrade_saved_state`` fills in
what a detector saved by an earlier version lacks; ``_DetectorBase.__setstate__``
calls it.

The detector classes keep their import paths in ``models.base``, which old
pickles name, and every name moved here stays importable from there.
"""

import json
import pickle
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import jax
import numpy as np
import xarray as xr
from xarray.conventions import encode_dataset_coordinates

import non_local_detector  # resolves load_model's TypeVar bound
from non_local_detector._formula_grammar import UntrustedFormula
from non_local_detector._transition_estimation import _row_smoothness
from non_local_detector.discrete_state_transitions import _smoothness_matrix
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods import (
    _record_legacy_encoding_algorithm,
    _unify_stored_encoding_values,
)
from non_local_detector.models._em import (
    _restore_em_diagnostics,
)
from non_local_detector.models._results import (
    label_checkpointed_result,
    unify_marginal_log_likelihoods,
)
from non_local_detector.models._state_space import (
    StateSpace,
    recorded_layout_parameters,
)
from non_local_detector.result_store import DEFAULT_MAX_READ_BYTES
from non_local_detector.transition_operators import DEFAULT_MAX_DENSE_BYTES

if TYPE_CHECKING:
    import non_local_detector.models.base
    from non_local_detector.models.base import _DetectorBase


# The detector class ``load_model`` is called on, and returns an instance of.
_Detector = TypeVar("_Detector", bound="non_local_detector.models.base._DetectorBase")

# Dataset attribute in which ``save_results`` records integer dtypes.
_INTEGER_DTYPES_ATTR = "non_local_detector_integer_dtypes"
# Dataset attribute in which ``save_results`` records the other attributes'
# types (see ``_attribute_type``).
_ATTRIBUTE_TYPES_ATTR = "non_local_detector_attribute_types"


def _attribute_type(value: object) -> str | None:
    """Return the type ``load_results`` gives a results attribute back.

    netCDF holds no booleans (``save_results`` stores them as integers),
    reads integers and floats back as NumPy scalars and a one-element array
    as a scalar. None for a value whose type is not recorded: a string, or
    an array of strings or bytes, which netCDF4 reads back as a list of
    strings. The names are those of the Result layout guide's attribute
    types.
    """
    if isinstance(value, (bool, np.bool_)):
        return "bool"
    if type(value) is int:
        return "int"
    if type(value) is float:
        return "float"
    if isinstance(value, np.ndarray) and value.ndim == 1 and value.dtype.kind in "biuf":
        return f"{value.dtype.name} array"
    return None


def _netcdf_attribute(value: object) -> object:
    """Return a results attribute in a form every netCDF format can store.

    netCDF holds no booleans, and netCDF3, written when neither netCDF4 nor
    h5netcdf is installed, no integers beyond 32 bits, such as a cache size in
    bytes. Floats hold such a value exactly up to 2**53. ``_attribute_type``
    records the type ``load_results`` restores.
    """
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if type(value) is int and not -(2**31) <= value < 2**31:
        return float(value)
    return value


def _restore_attribute(value: Any, attribute_type: str) -> Any:
    """Return an attribute as read from netCDF with its recorded type."""
    if attribute_type == "bool":
        return bool(value)
    if attribute_type == "int":
        return int(value)
    if attribute_type == "float":
        return float(value)
    dtype = attribute_type.removesuffix(" array")
    return np.atleast_1d(np.asarray(value, dtype=dtype))


# Constructor parameters added in 2026-04, with the value that reproduces how
# a detector saved before then was fitted: the fixed-count Dirichlet prior,
# no frozen discrete-transition rows (No-Spike was re-estimated too), and the
# single-bin Local state.
_PARAMETERS_BEFORE_THEY_EXISTED: dict[str, object] = {
    "discrete_transition_prior_weight": 0.0,
    "frozen_discrete_transition_rows": None,
    "local_position_std": None,
}


class _ModelUnpickler(pickle.Unpickler):
    """Unpickle a detector, including one saved with JAX 0.4.30 or earlier.

    Those JAX releases pickled each array's abstract value with a
    ``named_shape`` entry, which later releases no longer accept, so the
    detectors of the non_local_detector 0.6 releases that resolved to them
    raised ``TypeError`` on load. The entry is dropped; JAX no longer has
    named shapes.
    """

    def find_class(self, module: str, name: str) -> Any:
        found = super().find_class(module, name)
        if (module, name) != ("jax._src.array", "_reconstruct_array"):
            return found

        def reconstruct_array(*args: Any, **kwargs: Any) -> jax.Array:
            # (fun, args, arr_state, aval_state) in the JAX releases so far;
            # anything else passes through unchanged.
            if len(args) == 4 and isinstance(args[3], dict):
                aval_state = {k: v for k, v in args[3].items() if k != "named_shape"}
                args = (*args[:3], aval_state)
            return cast("jax.Array", found(*args, **kwargs))

        return reconstruct_array


def _upgrade_saved_state(detector: "_DetectorBase", state: dict[str, Any]) -> None:
    """Fill in what a detector unpickled from ``state`` lacks.

    ``_DetectorBase.__setstate__`` calls this after restoring ``state``, so
    detectors saved by earlier versions load with the attributes this
    version reads.

    Parameters
    ----------
    detector : _DetectorBase
        The detector being unpickled, with ``state`` restored.
    state : dict
        The pickled attributes.
    """
    # Constructor parameters added after a detector was saved: the values
    # under which it was fitted, so it prints and reports get_params.
    for name, value in _PARAMETERS_BEFORE_THEY_EXISTED.items():
        if name not in state:
            setattr(detector, name, value)
    # Detectors saved after a prediction carry its degenerate bins, which
    # decoding used to record on the detector; they describe that
    # recording, not the model.
    detector.__dict__.pop("_degenerate_timesteps_", None)
    # Earlier versions cached the environment lookup on the detector;
    # nothing reads it now.
    detector.__dict__.pop("_env_lookup_cache_", None)
    # Earlier versions kept each EM diagnostic in an attribute of its own.
    _restore_em_diagnostics(detector)
    covariate_data = state.get("_discrete_transition_covariate_data_")
    # The design is the fit's, whatever set_params changed since. A detector
    # saved before the state space recorded the transition has only its
    # current parameter.
    fitted_transition = getattr(
        state.get("state_space_"),
        "discrete_transition_type",
        detector.discrete_transition_type,
    )
    # A formula a saved model file was not trusted with stays unevaluated:
    # the copy is for inspection only, as the loaded model is.
    untrusted = isinstance(
        getattr(fitted_transition, "formula", None), UntrustedFormula
    )
    if (
        covariate_data is not None
        and detector.discrete_transition_design_matrix_ is None
        and not untrusted
    ):
        detector.discrete_transition_design_matrix_ = (
            fitted_transition.make_state_transition(covariate_data).design_matrix
        )
    # Detectors fitted before transition smoothing existed: no penalty
    # strengths and no covariance, so EM and intervals see an unsmoothed
    # fit that has not estimated its uncertainty.
    if "discrete_transition_coefficient_covariance_" not in state:
        detector.discrete_transition_coefficient_covariance_ = None
    if "discrete_transition_smoothness_matrix_" not in state:
        design = getattr(detector, "discrete_transition_design_matrix_", None)
        if design is None:
            detector.discrete_transition_smoothness_matrix_ = None
            detector.discrete_transition_smoothness_ = None
        else:
            penalties = _smoothness_matrix(design.design_info)
            detector.discrete_transition_smoothness_matrix_ = penalties
            # The design matrix is only set together with the coefficients.
            assert detector.discrete_transition_coefficients_ is not None
            detector.discrete_transition_smoothness_ = _row_smoothness(
                0.0,
                None,
                penalties,
                detector.discrete_transition_coefficients_.shape[1],
            )[0]
    # Detectors fitted before ``environments_`` existed kept the fitted
    # environments in ``environments``. They stay there, where code that
    # inspects old models reads them, and ``environments_`` is the same
    # tuple; only a new fit splits configuration from fitted copies. Those
    # releases stored a list, which the constructor (and so ``clone``)
    # turns into a tuple.
    if "environments_" not in state and any(
        env._is_fitted for env in detector.environments
    ):
        detector.environments = tuple(detector.environments)
        detector.environments_ = detector.environments
    _upgrade_state_space(detector, state)
    # Encoding models fitted before each recorded its algorithm, or before
    # the shared keys' values were NumPy arrays.
    encoding_model = state.get("encoding_model_")
    if isinstance(encoding_model, Mapping):
        for entry in encoding_model.values():
            _record_legacy_encoding_algorithm(entry)
            _unify_stored_encoding_values(entry)


# The attributes in which detectors saved before ``state_space_`` existed kept
# their fitted state layout and continuous transition.
_STATE_SPACE_ATTRIBUTES = (
    "n_discrete_states_",
    "state_ind_",
    "n_state_bins_",
    "bin_sizes_",
    "is_track_interior_state_bins_",
    "continuous_state_transitions_",
    "_continuous_transition_operator_",
    "_transition_representation_",
    "_max_dense_transition_bytes_",
)


def _upgrade_state_space(detector: "_DetectorBase", state: dict[str, Any]) -> None:
    """Gather the fitted layout of a detector saved before ``state_space_``.

    The stored arrays are kept as they are. Detectors saved before the
    structured transition existed hold a dense matrix built with the default
    byte limit.

    Raises
    ------
    ValidationError
        If the stored bin counts disagree with the stored state of each bin,
        or are counted for another number of states than the detector's
        ``state_names`` and ``observation_models`` name.
    """
    if "state_ind_" not in state:
        return  # unfitted, or saved with its state_space_
    stored = {
        name: detector.__dict__.pop(name, None) for name in _STATE_SPACE_ATTRIBUTES
    }
    state_ind = stored["state_ind_"]
    bin_sizes = stored["bin_sizes_"]
    if (
        bin_sizes is None
        or not len(bin_sizes)
        == len(detector.state_names)
        == len(detector.observation_models)
        or not np.array_equal(
            np.bincount(np.asarray(state_ind), minlength=len(bin_sizes)), bin_sizes
        )
    ):
        msg = "The saved detector's states disagree with its state bins"
        raise ValidationError(
            msg,
            expected="one bin count, state name and observation model per state, "
            "each bin count counting the states in state_ind_",
            got=f"bin_sizes_ {bin_sizes}, {len(detector.state_names)} state_names, "
            f"{len(detector.observation_models)} observation_models",
            hint="Refit the detector with the version that saved it, or with this one.",
        )
    representation = stored["_transition_representation_"]
    max_bytes = stored["_max_dense_transition_bytes_"]
    detector.state_space_ = StateSpace(
        **recorded_layout_parameters(detector),
        state_ind=state_ind,
        bin_sizes=bin_sizes,
        is_track_interior=stored["is_track_interior_state_bins_"],
        continuous_transitions=stored["continuous_state_transitions_"],
        transition_operator=stored["_continuous_transition_operator_"],
        transition_representation="dense" if representation is None else representation,
        max_dense_transition_bytes=DEFAULT_MAX_DENSE_BYTES
        if max_bytes is None
        else int(max_bytes),
    )


def _variables_beyond_read_budget(results: xr.Dataset) -> dict[str, int]:
    """Bytes of each variable too large to read from its result store whole.

    A checkpointed result (one with ``_native_metadata``) reads its spatial
    variables from its result store at most ``max_read_bytes`` at a time.
    Results read lazily from a netCDF file have no such limit. Coordinates
    are in memory (the result store holds data variables only), though
    xarray reports an index as not.

    Returns
    -------
    nbytes : dict of str to int
        Empty for results that are not read from a result store.
    """
    metadata = results.attrs.get("_native_metadata")
    if not metadata:
        return {}
    budget = int(metadata["max_read_bytes"])
    # xarray has no public way to ask whether a variable is in memory without
    # reading it; a test checks that this private property still answers
    # (and an xarray without it leaves the error to the read itself).
    return {
        str(name): array.nbytes
        for name, array in results.data_vars.items()
        if not getattr(array.variable, "_in_memory", True) and array.nbytes > budget
    }


def _block_rows(variable: xr.Variable, budget: int) -> int:
    """Rows along the first dimension that ``budget`` bytes hold; 0 if none."""
    if not variable.ndim:
        return 0
    return budget // (variable.nbytes // variable.shape[0])


def _require_writable_in_blocks(results: xr.Dataset, too_large: dict[str, int]) -> None:
    """Raise unless each variable of ``too_large`` can be written in blocks.

    That takes netCDF4, the writer the blocks are written with (xarray's
    other writers, netCDF3 and h5netcdf, write each variable whole), and a
    read budget of at least one row of each variable.

    Raises
    ------
    ValidationError
        Naming each such variable.
    """
    budget = int(results.attrs["_native_metadata"]["max_read_bytes"])
    msg = (
        f"Cannot save the results: {too_large} (bytes) are read lazily "
        f"from their checkpointed result store, at most max_read_bytes="
        f"{budget} at a time"
    )
    alternatives = (
        "keep the result store directory, which load_results reopens, or "
        "save a selection (results.isel(time=...)) of at most max_read_bytes, "
        "or reopen the store with load_results(path, max_read_bytes=...) "
    )
    try:
        import netCDF4  # noqa: F401
    except ImportError:
        raise ValidationError(
            msg + ", and writing a variable in blocks of rows needs netCDF4",
            hint="Install netCDF4 (pip install netCDF4) to save results of "
            f"any size, or {alternatives}large enough to hold each variable "
            "in memory.",
        ) from None
    rows_too_large = [
        name
        for name in too_large
        if not _block_rows(results.data_vars[name].variable, budget)
    ]
    if rows_too_large:
        raise ValidationError(
            msg + f", less than one row of {rows_too_large}",
            hint=f"Either {alternatives}of at least one row of each variable.",
        )


def _encoded_rows(
    store: "xr.backends.NetCDF4DataStore", name: str, variable: xr.Variable, rows: slice
) -> xr.Variable:
    """Rows of ``variable`` along its first dimension, as ``store`` writes them."""
    cf_encoded = xr.conventions.encode_cf_variable(
        variable.isel({variable.dims[0]: rows}), name=name
    )
    return store.encode_variable(cf_encoded, name=name)  # type: ignore[no-any-return,no-untyped-call]  # untyped in xarray


def _write_in_blocks(
    path: Path, dataset: xr.Dataset, names: Sequence[str], budget: int
) -> None:
    """Add variables to a netCDF4 file, reading at most ``budget`` bytes at a time.

    Each variable is written as xarray writes it whole, in blocks of rows
    along its first dimension: xarray's netCDF4 store creates it from its
    CF encoding (storage dtype, fill value, compression, chunking and
    attributes, with its coordinates named in a ``coordinates``
    attribute), and each block is encoded the same way before it is written.

    Parameters
    ----------
    path : Path
        The netCDF4 file xarray wrote of ``dataset`` without ``names``.
    dataset : xr.Dataset
        The results as they are saved.
    names : sequence of str
        Lazily read data variables of ``dataset`` that the file does not
        hold yet.
    budget : int
        Largest read, in bytes; at least one row of each variable.
    """
    # xarray names the coordinates of each variable in its attributes, and
    # in the file's the coordinates that no variable has the dimensions of.
    encoded, attributes = encode_dataset_coordinates(dataset)
    store = xr.backends.NetCDF4DataStore.open(path, mode="a")  # type: ignore[no-untyped-call]  # untyped in xarray
    try:
        file = store.ds
        if "coordinates" in attributes:
            file.setncattr("coordinates", attributes["coordinates"])
        elif "coordinates" in file.ncattrs():
            file.delncattr("coordinates")
        for name in names:
            variable = encoded[name]
            for dim, size in variable.sizes.items():
                if dim not in file.dimensions:
                    file.createDimension(dim, size)
            # The file's variable takes its form from one encoded row; its
            # full shape costs no memory.
            first = _encoded_rows(store, name, variable, slice(0, 1))
            template = xr.Variable(
                first.dims,
                np.broadcast_to(np.zeros((), first.dtype), variable.shape),
                attrs=first.attrs,
                encoding=first.encoding,
            )
            target, _ = store.prepare_variable(name, template)
            rows = _block_rows(variable, budget)
            for start in range(0, variable.shape[0], rows):
                block = slice(start, start + rows)
                target[block] = _encoded_rows(store, name, variable, block).values
    finally:
        store.close()


class _PersistenceMixin:
    """Saving and loading methods of ``_DetectorBase``."""

    def save_model(self, filename: str | Path = "model.nld") -> None:
        """
        Save the detector to a file.

        The file is a zip of JSON documents (the configuration and the
        fitted state) and ``.npy`` arrays, which ``load_model`` reads in this
        and every later version of non_local_detector, and which can be read
        without it (see the "Saving and loading models" documentation). It
        stores what the fit learned, and the inputs of the structures it
        rebuilds on load (environment grids, the continuous transition and
        any covariate design), not the structures themselves, except for
        continuous transition blocks that a load would not rebuild exactly
        (one built from fit data, or one an earlier version built, in a
        detector it pickled), which are stored so that the file decodes as
        the detector does. ``.nld`` is the conventional suffix.

        Parameters
        ----------
        filename : str or Path, optional
            Where to write the model, by default "model.nld". An existing file
            is replaced.

        Raises
        ------
        ValidationError
            If the detector, or an object its parameters hold (a custom
            transition, for example), is of a type that is not registered for
            saving (see ``non_local_detector.model_format.register_type``),
            it is a loaded detector whose rebuilt structures no longer match
            the saved ones, or its ``state_names``, ``observation_models``,
            ``continuous_transition_types``, ``local_position_std``,
            ``discrete_transition_type``, ``discrete_initial_conditions`` or
            ``environments`` changed after it was fitted (``set_params``), or
            it holds a continuous transition block that a load would rebuild
            differently and that is too large to store within
            ``max_dense_transition_bytes``.
        NotFittedError
            If the detector is only partly fitted, or lacks what ``load_model``
            requires of a fitted file, as one pickled by an earlier release
            can; refit it.
        """
        from non_local_detector.model_format._detector import save_detector

        save_detector(cast("_DetectorBase", self), filename)

    @classmethod
    def load_model(  # type: ignore[misc]
        cls: "type[_Detector]",
        filename: str | Path = "model.nld",
        *,
        trust_formulas: bool = False,
    ) -> "_Detector":
        """
        Load a detector saved with ``save_model``, or pickled by earlier releases.

        The file must hold an instance of the class this is called on or of a
        subclass: ``SortedSpikesDetector.load_model`` loads any sorted-spikes
        detector, ``NonLocalSortedSpikesDetector.load_model`` only that
        detector or a subclass of it.

        The format is detected from the file's first bytes, not its suffix.
        A file in the saved-model format is read without running code from
        it, each array decompressed straight into place, and is closed before
        this returns. Its environment grids, continuous transition and
        covariate design are rebuilt; before the loaded detector first
        decodes, they are compared with fingerprints saved with the model,
        and if they differ (because the code that rebuilds them changed)
        decoding raises ``ValidationError`` asking for a refit. Inspecting the
        model always works. A file written in a newer format version is
        refused, naming the version to upgrade to.

        patsy evaluates a covariate transition's formula as Python, and a
        saved file may be someone else's. Unless ``trust_formulas`` is True,
        a formula outside the formula grammar for files (covariate names,
        numbers, arithmetic, the package's spline transforms, elementwise
        numpy functions such as ``np.log`` and ``np.sin``, and ``C()`` with
        patsy's contrasts) is not evaluated: the model loads for inspection
        only, with a ``ParameterWarning`` naming the formula, and its
        transition's ``formula`` is an inert ``UntrustedFormula`` that
        copies, pickles and ``sklearn.clone`` carry. Decoding, fitting,
        transition intervals, transition plots and ``save_model`` of the
        model or any copy raise ``ValidationError`` until the transition is
        given a formula of your own. A formula within the grammar is a
        ``LoadedFormula`` (a ``str``), checked again with the covariate names
        when a design is built from it. By default loading never runs code
        from a ``.nld`` file, but a crafted file can still make loading or
        decoding slow or memory-hungry (e.g. very large spline
        interactions), so load files from untrusted sources with care.

        A pickle saved by an earlier release loads for inspection, including
        one pickled with JAX 0.4.30 or earlier. Decoding with one fitted
        before rates were fitted in Hz (the 0.6 releases) raises
        ``ValidationError`` asking for a refit. ``convert_model`` rewrites a
        pickle that can decode in the saved-model format.

        .. warning::

            Only load pickles from trusted sources. Pickle files can execute
            arbitrary code during deserialization, so a pickle's formula is
            not checked and ``trust_formulas`` does not apply to it.

        Parameters
        ----------
        filename : str or Path, optional
            Filename to load the model from, by default "model.nld".
        trust_formulas : bool, optional
            Evaluate a saved model's covariate transition formula even if it
            is outside the formula grammar, by default False. Pass True only
            for a file you trust, such as one you saved yourself.

        Returns
        -------
        detector
            The loaded detector, an instance of the class this is called on.

        Raises
        ------
        ValidationError
            If the file names a type not registered in this session (import
            the package that registers it first), was written in a newer
            format version, or holds an object that is not an instance of the
            class this is called on.
        DataError
            If the file is corrupt or was edited (an array that does not
            match its checksum, a malformed or missing entry).

        Warns
        -----
        DataQualityWarning
            Once, if the file holds names this version does not read (a
            newer version wrote it), which are ignored.
        """
        from non_local_detector.model_format._container import is_saved_model_format

        loaded: object
        if is_saved_model_format(filename):
            from non_local_detector.model_format._detector import load_detector

            loaded = load_detector(filename, trust_formulas=trust_formulas)
        else:
            with Path(filename).open("rb") as f:
                loaded = _ModelUnpickler(f).load()
        if not isinstance(loaded, cls):
            msg = f"{filename} holds a {type(loaded).__qualname__}, not a {cls.__qualname__}"
            raise ValidationError(
                msg,
                hint=f"Load it with {type(loaded).__qualname__}.load_model, or "
                "the load_model of a class it derives from."
                if hasattr(loaded, "load_model")
                else "It is not a saved detector.",
            )
        return loaded

    @staticmethod
    def save_results(results: xr.Dataset, filename: str = "results.nc") -> None:
        """
        Save the results to a netCDF file.

        ``state_bins`` is a MultiIndex, which netCDF does not support, so it
        is converted before saving. Boolean attributes are stored as integers,
        integer attributes beyond 32 bits as floats (exact up to 2**53), and
        the internal ``_native_metadata`` attribute is dropped. The dtype
        of each integer variable and coordinate, and the type of each
        boolean, integer, float and numeric-array attribute, are recorded so
        that ``load_results`` restores them: netCDF3, written when neither netCDF4 nor h5netcdf is
        installed, stores int64 as int32, and netCDF reads a boolean attribute
        back as an integer and a one-element array as a scalar.

        A variable of a checkpointed result that is larger than its result
        store's ``max_read_bytes`` cannot be read in one piece. It is read
        and written in blocks of rows within that budget, which needs
        netCDF4 (xarray's other writers, netCDF3 and h5netcdf, write each
        variable whole), so a result of any size is saved without holding it
        in memory. The file is the one a save of the whole variables writes,
        each variable's ``encoding`` included.

        The file is written beside ``filename`` and replaces it once
        complete, so a failed save leaves an existing file unchanged.

        Parameters
        ----------
        results : xr.Dataset
            Decoding results.
        filename : str, optional
            Name to save, by default "results.nc".

        Raises
        ------
        ValidationError
            If a variable of a checkpointed result, read lazily from its
            result store, is larger than the store's ``max_read_bytes`` and
            netCDF4 is not installed, or one row of it is larger.
        """
        in_blocks = _variables_beyond_read_budget(results)
        if in_blocks:
            _require_writable_in_blocks(results, in_blocks)
        export = (
            results.reset_index("state_bins")
            if "state_bins" in results.indexes
            else results.copy(deep=False)
        )
        export.attrs = {
            name: _netcdf_attribute(value)
            for name, value in results.attrs.items()
            if name != "_native_metadata"
        }
        export.attrs[_ATTRIBUTE_TYPES_ATTR] = json.dumps(
            {
                str(name): attribute_type
                for name, value in results.attrs.items()
                if name != "_native_metadata"
                and (attribute_type := _attribute_type(value)) is not None
            }
        )
        export.attrs[_INTEGER_DTYPES_ATTR] = json.dumps(
            {
                str(name): variable.dtype.name
                for name, variable in export.variables.items()
                if variable.dtype.kind in "iu"
            }
        )
        path = Path(filename)
        partial = path.with_name(path.name + ".partial")
        try:
            if in_blocks:
                # xarray writes the rest, then each block is appended.
                export.drop_vars(list(in_blocks)).to_netcdf(partial, engine="netcdf4")
                _write_in_blocks(
                    partial,
                    export,
                    list(in_blocks),
                    int(results.attrs["_native_metadata"]["max_read_bytes"]),
                )
            else:
                export.to_netcdf(partial)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)

    @staticmethod
    def load_results(
        filename: str | Path = "results.nc",
        *,
        max_read_bytes: int = DEFAULT_MAX_READ_BYTES,
    ) -> xr.Dataset:
        """
        Load results saved by ``save_results`` or a checkpointed result_path.

        A netCDF file is read lazily and gets its ``state_bins`` MultiIndex
        back, its integer variables and coordinates the dtypes they were
        saved with and its attributes their types; closing the returned
        dataset closes the file. A directory is opened as a checkpointed
        result store with lazy arrays.

        Parameters
        ----------
        filename : str or Path, optional
            A netCDF file or checkpointed result directory, by default
            "results.nc".
        max_read_bytes : int, optional
            Maximum bytes in one explicit read of a result directory's lazy
            arrays, by default 512 MiB. Ignored for netCDF files.

        Returns
        -------
        xr.Dataset
            Decoding results
        """
        if Path(filename).is_dir():
            from non_local_detector.result_store import open_result_store

            results = open_result_store(filename, max_read_bytes=max_read_bytes)
            metadata = results.attrs.get("_native_metadata")
            if metadata:
                metadata = {**metadata, "max_read_bytes": max_read_bytes}
                results.attrs["_native_metadata"] = metadata
                return label_checkpointed_result(results, metadata)
            return results
        opened = xr.open_dataset(filename)
        results = opened
        attribute_types = json.loads(results.attrs.pop(_ATTRIBUTE_TYPES_ATTR, "{}"))
        for name, attribute_type in attribute_types.items():
            if name in results.attrs:
                results.attrs[name] = _restore_attribute(
                    results.attrs[name], attribute_type
                )
        if _INTEGER_DTYPES_ATTR in results.attrs:
            integer_dtypes = json.loads(results.attrs.pop(_INTEGER_DTYPES_ATTR))
        else:
            # Files saved before the dtypes were recorded: restore state_ind.
            integer_dtypes = {"state_ind": np.dtype(int).name}
        # Only a still-integer variable is restored: one edited to another
        # dtype after saving (say, float with NaN) keeps its values.
        restored = {
            name: results.variables[name].astype(dtype)
            for name, dtype in integer_dtypes.items()
            if name in results.variables
            and results.variables[name].dtype.kind in "iu"
            and results.variables[name].dtype != dtype
        }
        results = results.assign_coords(
            {name: value for name, value in restored.items() if name in results.coords}
        ).assign(
            {
                name: value
                for name, value in restored.items()
                if name in results.data_vars
            }
        )
        unify_marginal_log_likelihoods(results.attrs)
        if "state_bins" in results.dims:
            if "state_ind" in results.dims:
                # Earlier versions saved state_ind on a dimension of its own.
                results = results.drop_vars("state_ind").assign_coords(
                    state_ind=("state_bins", results["state_ind"].values)
                )
            # Scalar state/environment coordinates are also attached to this
            # array, but only the original one-dimensional levels form its
            # spatial index; state_ind and environment are plain coordinates
            # along it.
            coord_names = [
                name
                for name, coordinate in results.coords.items()
                if name not in {"state_bins", "state_ind", "environment"}
                and coordinate.dims == ("state_bins",)
            ]
            # netCDF reads string levels back as fixed-width strings; the
            # MultiIndex the results were built with (pandas) holds objects.
            results = results.assign_coords(
                {
                    name: results[name].astype(object)
                    for name in coord_names
                    if results[name].dtype.kind == "U"
                }
            ).set_index(state_bins=coord_names)
        # The transformations above drop the file's close handle; closing the
        # returned results (or leaving a ``with`` block) must close the file.
        results.set_close(opened.close)
        return results
