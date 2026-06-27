from src.data.batch import SpectraBatch, MolBatch, MCSBatch
import dgl
import numpy as np
import torch
import dgllife.utils as chemutils
from rdkit import Chem
import re
from torch.nn.utils.rnn import pad_sequence
import os
import json
from typing import Any, Optional, Union

class DataCollection:
    """
    Registry of raw data objects loaded from disk, shared across feature extractors.

    Data is stored under integer keys defined as class constants. Feature
    handlers call ``register_data`` once at setup and ``get_data`` at feature
    extraction time, avoiding repeated disk reads.

    Class Attributes
    ----------------
    DATA_TSV_KEY : int
        Key for the spectrum metadata ``pandas.DataFrame``.
    SUBFORMULA_KEY : int
        Key for the path to the folder of per-spectrum subformula JSON files.
    SPECID_TSV_ROW_KEY : int
        Key for the ``dict`` mapping spectrum identifier to its row index in
        the TSV DataFrame.
    """

    DATA_TSV_KEY = 0
    SUBFORMULA_KEY = 1
    SPECID_TSV_ROW_KEY = 2

    def __init__(self):
        self.data_collection = {}

    def register_data(self, data_key: str, data: Any) -> None:
        """
        Store a data object under ``data_key``.

        Parameters
        ----------
        data_key : int
            One of the class-level key constants (``DATA_TSV_KEY``,
            ``SUBFORMULA_KEY``, ``SPECID_TSV_ROW_KEY``).
        data : any
            The data object to store.
        """
        self.data_collection[data_key] = data

    def get_data(self, data_key: str) -> Any:
        """
        Retrieve the data object stored under ``data_key``.

        Parameters
        ----------
        data_key : int
            One of the class-level key constants.

        Returns
        -------
        any
            The data object previously registered under ``data_key``.
        """
        return self.data_collection[data_key]

def get_from_batch(
    batch_field: Union[torch.Tensor, dict[str, torch.Tensor]],
    features: Optional[Union["GenericFeature", "FeatureGroup"]],
    rep_dict: Optional[dict[str, torch.Tensor]] = None,
) -> Optional[torch.Tensor]:
    """
    Extract and concatenate feature tensors from a batch field.

    Given a field from a ``Batch`` object and a feature (or
    ``FeatureGroup``) descriptor, retrieves the corresponding tensor(s) and
    returns them — concatenated along the last dimension when multiple
    sub-features are requested.

    RepresentationFeatures, extract by matching name from rep_dict. When batch_field is a tensor, we assume the tensor corresponds
    to the feature otherwise when batch_field is a dict we collect by matching names. 

    Parameters
    ----------
    batch_field : torch.Tensor or dict[str, torch.Tensor]
        A field from a ``Batch`` (e.g. ``node_features``). May be a plain
        tensor or a name-keyed dict of tensors.
    features : GenericFeature or FeatureGroup or None
        The feature descriptor(s) to extract. If ``None``, returns ``None``
        immediately. A feature group with multiple features will concatenate all features extract togethor
    rep_dict : dict[str, torch.Tensor], optional
        Lookup table for ``RepresentationFeature`` values, keyed by feature
        name. Must be provided (and be a ``dict``) used by RepresentationFeature to extract by matching name

    Returns
    -------
    torch.Tensor or None
        ``None`` if ``features`` is ``None``; a single tensor if one
        sub-feature is requested; the sub-feature tensors concatenated along
        ``dim=-1`` otherwise.

    Raises
    ------
    AssertionError
        If ``rep_dict`` is not a ``dict``.
    Exception
        If the resolved sub-feature list is empty.
    """
    if features is None:
        return None

    assert type(rep_dict) == dict

    def get_feat_value(f: "GenericFeature") -> torch.Tensor:
        if isinstance(f, RepresentationFeature):
            return rep_dict[f.name]
        elif type(batch_field) == dict:
            return batch_field[f.name]
        else:
            return batch_field

    feat_list = features.feat_list if type(features) == FeatureGroup else [features]

    sub_feat_list = [get_feat_value(f) for f in feat_list]

    if len(sub_feat_list) == 0:
        raise Exception('No features were given to collect')
    elif len(sub_feat_list) == 1:
        return sub_feat_list[0]
    else:
        return torch.cat(sub_feat_list, dim=-1)

class GenericFeature(object):
    """
    Abstract base class for all feature extractors.

    Parameters
    ----------
    name : str
        Unique identifier for this feature, used as a key when storing and
        retrieving feature tensors from batch dicts and data caches.
    """

    def __init__(self, name: str) -> None:
        super(GenericFeature, self).__init__()
        self.name = name

    def is_complete(self) -> bool:
        """
        Return whether this feature extractor is fully configured. Mainly used when dimension size is not known during construction

        Returns
        -------
        bool
            ``True`` by default; subclasses may override to return ``False``
            when required sub-features have not been set.
        """
        return True



class SpectraFeature(GenericFeature):
    """
    Feature extractor for mass spectra, grouping per-peak m/z, intensity, and
    formula features into named categories.

    Subformula peak data is loaded from MIST JSON files on
    disk when ``use_subformula_peaks=True``.

    Parameters
    ----------
    name : str
        Unique identifier for this feature extractor.
    mz_features : GenericFeature or FeatureGroup or None
        Feature descriptor(s) for per-peak m/z values.
    intensity_features : GenericFeature or FeatureGroup or None
        Feature descriptor(s) for per-peak intensity values.
    formula_features : GenericFeature or FeatureGroup or None
        Feature descriptor(s) for per-peak molecular formula encodings.
    use_subformula_peaks : bool, optional
        If ``True``, load peaks from MIST subformula JSON files instead of the
        raw spectrum TSV.
    add_precursor_peak : bool, optional
        If ``True`` and the precursor formula is not already among the
        subformula peaks, append it with ``precursor_intensity``.
    precursor_intensity : float, optional
        Intensity assigned to the precursor peak when it is added or already
        present (will modify existing intensity of precursor m/z).
    norm_stats : dict or None, optional
        Normalization statistics (e.g. ``{'max_mz': 1000}``); peaks with m/z
        above ``max_mz`` are discarded when set.

    Class Attributes
    ----------------
    SPEC_ID : str
        Key used to store the spectrum identifier in dataset entry dicts.
    PAD : int
        Padding value used when collating variable-length peak sequences.
    """

    SPEC_ID = 'spec_id'
    PAD = -1

    def __init__(self, name, mz_features, intensity_features, formula_features, use_subformula_peaks=True, add_precursor_peak=True, precursor_intensity=1.1, norm_stats=None):
        super().__init__(name)
        self.mz_features = mz_features
        self.intensity_features = intensity_features
        self.formula_features = formula_features

        self.use_subformula_peaks = use_subformula_peaks
        self.add_precursor_peak = add_precursor_peak
        self.precursor_intensity = precursor_intensity
        self.norm_stats = norm_stats

    def _get_subformula(self, spec_id, data_collection):
        """
        Load and preprocess subformula peaks for a single spectrum from disk.

        Reads the MIST subformula JSON for ``spec_id``, optionally appends the
        precursor peak, sorts by m/z, and trims to peaks within ``max_mz``.
        Falls back to a single precursor peak if the JSON cannot be read.

        Keep only top 50 highest intensity peaks

        Parameters
        ----------
        spec_id : str
            Spectrum identifier; the JSON file is expected at
            ``<subformula_path>/<spec_id>.json``.
        data_collection : DataCollection
            Provides the metadata TSV (for precursor m/z and formula) and the
            subformula folder path.

        Returns
        -------
        formula_mzs : numpy.ndarray
            m/z values of the top-50 peaks sorted by m/z, filtered by
            ``max_mz``.
        formula_intens : numpy.ndarray
            Corresponding intensity values.
        formulas : numpy.ndarray
            Corresponding molecular formula strings.
        """
        row_i = data_collection.get_data(DataCollection.SPECID_TSV_ROW_KEY)[spec_id]
        spec_row = data_collection.get_data(DataCollection.DATA_TSV_KEY).iloc[row_i]

        prec_mz = spec_row['precursor_mz']
        formula = spec_row['formula']

        subformula_path = data_collection.get_data(DataCollection.SUBFORMULA_KEY)

        with open(os.path.join(subformula_path, spec_id + '.json')) as f:
            data = json.load(f)

        try:
            with open(os.path.join(subformula_path, spec_id + '.json')) as f:
                data = json.load(f)
            mzs = np.array(data['output_tbl']['mz'])
            formulas = np.array(data['output_tbl']['formula'])
            intensities = np.array(data['output_tbl']['ms2_inten'])
        except:
            mzs = None
            formulas = None
            intensities = None

        if mzs is None:
            mzs = np.array([prec_mz])
            intensities = np.array([self.precursor_intensity])
            formulas = np.array([formula])
        else:
            if formula not in formulas and self.add_precursor_peak:
                mzs = np.concatenate([mzs, [prec_mz]])
                formulas = np.concatenate([formulas, [formula]])
                intensities = np.concatenate([intensities, [self.precursor_intensity]])
            elif formula in formulas:
                idx = np.where(formulas == formula)[0][0]
                intensities[idx] = self.precursor_intensity

        sort_idx = intensities.argsort()[::-1]
        sort_idx = sort_idx[:50]
        mzs = mzs[sort_idx]
        intensities = intensities[sort_idx]
        formulas = formulas[sort_idx]

        sort_idx = mzs.argsort()
        formula_mzs = mzs[sort_idx]
        formula_intens = intensities[sort_idx]
        formulas = formulas[sort_idx]

        if self.norm_stats is not None:
            peak_idx = np.where(formula_mzs <= self.norm_stats['max_mz'])[0]
            formula_mzs = formula_mzs[peak_idx]
            formula_intens = formula_intens[peak_idx]
            formulas = formulas[peak_idx]

        return formula_mzs, formula_intens, formulas


    def store_data(self, spec_id, data_collection):
        """
        Compute and yield per-feature-name tensors for a single spectrum. These yielded values are used by Dataset object during constructor to save into a cache.
        Calculates/read shared subformula preprocessing to be used for features which use subformula

        Iterates over m/z, intensity, and formula feature groups in order,
        yielding ``(name, tensor)`` pairs that the dataset caches for later
        retrieval via ``get_entry``.

        Parameters
        ----------
        spec_id : str
            Spectrum identifier.
        data_collection : DataCollection
            Provides spectrum metadata and subformula data.

        Yields
        ------
        name : str
            The sub-feature name.
        feat : any
            The computed feature value (tensor or array).
        """
        if self.use_subformula_peaks:
            formula_mzs, formula_intens, formulas = self._get_subformula(spec_id, data_collection)

        if self.mz_features is None:
            pass
        else:
            feat_list = self.mz_features.feat_list if type(self.mz_features) == FeatureGroup else [self.mz_features]
            for mz_feature in feat_list:
                if mz_feature.USE_FORMULA:
                    mz_feat = mz_feature.store_data(spec_id, formula_mzs, data_collection)
                    yield mz_feature.name, mz_feat
                else:
                    mz_feat = mz_feature.store_data(spec_id, data_collection)
                    yield mz_feature.name, mz_feat

        if self.intensity_features is None:
            pass
        else:
            feat_list = self.intensity_features.feat_list if type(self.intensity_features) == FeatureGroup else [self.intensity_features]
            for intensity_feature in feat_list:
                if intensity_feature.USE_FORMULA:
                    intens_feat = intensity_feature.store_data(spec_id, formula_intens, data_collection)
                    yield intensity_feature.name, intens_feat
                else:
                    intens_feat = intensity_feature.store_data(spec_id, data_collection)
                    yield intensity_feature.name, intens_feat

        if self.formula_features is None:
            pass
        else:
            feat_list = self.formula_features.feat_list if type(self.formula_features) == FeatureGroup else [self.formula_features]
            for formula_feature in feat_list:
                if formula_feature.USE_FORMULA:
                    formula_feat = formula_feature.store_data(spec_id, formulas, data_collection)
                    yield formula_feature.name, formula_feat
                else:
                    formula_feat = formula_feature.store_data(spec_id, data_collection)
                    yield formula_feature.name, formula_feat

    def get_entry(self, spec_id, curr_spec):
        """
        Yield per-feature-name tensors using pre-cached values from dataset to yield for dataset `__getitem__`

        Parameters
        ----------
        spec_id : str
            Spectrum identifier (forwarded to sub-feature ``get_entry`` calls).
        curr_spec : dict
            Cached feature dict for this spectrum, keyed by sub-feature name,
            as stored by ``store_data``.

        Yields
        ------
        name : str
            The sub-feature name.
        feat : any
            The feature tensor processed for each feature from each category
        """
        if self.mz_features is not None:
            feat_list = self.mz_features.feat_list if type(self.mz_features) == FeatureGroup else [self.mz_features]
            for mz_feature in feat_list:
                curr_mzs = curr_spec[mz_feature.name]
                mz_feat = mz_feature.get_entry(spec_id, curr_mzs)
                yield mz_feature.name, mz_feat

        if self.intensity_features is not None:
            feat_list = self.intensity_features.feat_list if type(self.intensity_features) == FeatureGroup else [self.intensity_features]
            for intens_feature in feat_list:
                curr_intens = curr_spec[intens_feature.name]
                intens_feat = intens_feature.get_entry(spec_id, curr_intens)
                yield intens_feature.name, intens_feat

        if self.formula_features is not None:
            feat_list = self.formula_features.feat_list if type(self.formula_features) == FeatureGroup else [self.formula_features]
            for formula_feature in feat_list:
                curr_formulas = curr_spec[formula_feature.name]
                formulas_feat = formula_feature.get_entry(spec_id, curr_formulas)
                yield formula_feature.name, formulas_feat

    def collate(self, batch):
        """
        Collate a list of dataset entries into a ``SpectraBatch``, running collate method from each feature.

        Parameters
        ----------
        batch : list of dict
            Each dict is a dataset ``__getitem__`` entry containing the keys
            produced by ``get_entry`` plus ``SpectraFeature.SPEC_ID``.

        Returns
        -------
        SpectraBatch
            Batched m/z, intensity, and formula tensors (or dicts of tensors
            when the corresponding feature is a ``FeatureGroup``).
        """
        spec_ids = [curr_entry[SpectraFeature.SPEC_ID] for curr_entry in batch]

        if self.mz_features is None:
            mz = None
        elif type(self.mz_features) == FeatureGroup:
            mz = {f.name: f.collate(batch) for f in self.mz_features.feat_list}
        else:
            mz = self.mz_features.collate(batch)

        if self.intensity_features is None:
            intensity = None
        elif type(self.intensity_features) == FeatureGroup:
            intensity = {f.name: f.collate(batch) for f in self.intensity_features.feat_list}
        else:
            intensity = self.intensity_features.collate(batch)

        if self.formula_features is None:
            formulas = None
        elif type(self.formula_features) == FeatureGroup:
            formulas = {f.name: f.collate(batch) for f in self.formula_features.feat_list}
        else:
            formulas = self.formula_features.collate(batch)

        return SpectraBatch(spec_ids, mz, intensity, formulas)

    def get_dim(self):
        """
        Return the output dimensionality of each active feature group.

        Returns
        -------
        dict[str, int]
            Maps each non-``None`` feature group name to its output dimension.
        """
        dims = {}
        if self.mz_features is not None:
            dims[self.mz_features.name] = self.mz_features.get_dim()
        if self.intensity_features is not None:
            dims[self.intensity_features.name] = self.intensity_features.get_dim()
        if self.formula_features is not None:
            dims[self.formula_features.name] = self.formula_features.get_dim()
        return dims

    def is_complete(self) -> bool:
        """
        Return whether all active sub-features are fully configured.

        Returns
        -------
        bool
            ``True`` if every non-``None`` sub-feature reports ``is_complete()
            == True``, ``False`` otherwise.
        """
        curr_completed = True
        if self.formula_features is not None:
            curr_completed = curr_completed and self.formula_features.is_complete()
        if self.mz_features is not None:
            curr_completed = curr_completed and self.mz_features.is_complete()
        if self.intensity_features is not None:
            curr_completed = curr_completed and self.intensity_features.is_complete()

        return curr_completed

class PeakMZFeature(GenericFeature):
    """
    Per-peak m/z feature read directly from the spectrum metadata TSV.

    Reads the comma-separated ``mzs`` column for each spectrum and normalizes
    values to ``[0, 1]`` by dividing by ``max_mz`` at retrieval time.

    Parameters
    ----------
    name : str
        Unique identifier for this feature.
    max_mz : float
        Maximum m/z value used for normalization.
    """

    def __init__(self, name, max_mz):
        super().__init__(name)
        self.max_mz = max_mz
        self.USE_FORMULA = False

    def store_data(self, spec_id, data_collection):
        """
        Load and parse raw m/z values from the metadata TSV.

        Parameters
        ----------
        spec_id : str
            Spectrum identifier.
        data_collection : DataCollection
            Provides the metadata TSV and the spec-id-to-row index map.

        Returns
        -------
        numpy.ndarray
            Raw m/z values as a float array.
        """
        row_i = data_collection.get_data(DataCollection.SPECID_TSV_ROW_KEY)[spec_id]
        spec_row = data_collection.get_data(DataCollection.DATA_TSV_KEY).iloc[row_i]

        mzs = spec_row['mzs']
        mzs = np.array(mzs.split(',')).astype(float)

        return mzs

    def get_entry(self, spec_id, curr_mzs):
        """
        Normalize stored m/z values.

        Parameters
        ----------
        spec_id : str
            Spectrum identifier (unused; present for interface consistency).
        curr_mzs : numpy.ndarray
            Raw m/z array returned by ``store_data``.

        Returns
        -------
        numpy.ndarray
            m/z values normalized by ``max_mz``.
        """
        return curr_mzs/self.max_mz

    def collate(self, batch):
        """
        Collate normalized m/z arrays from a batch into a padded tensor.

        Parameters
        ----------
        batch : list of dict
            Each dict is a dataset entry containing the key ``self.name`` with
            the normalized m/z array from ``get_entry``.

        Returns
        -------
        torch.Tensor, shape (batch_size, max_peaks, 1)
            Padded m/z tensor with a trailing feature dimension.
        """
        mzs = [torch.FloatTensor(curr_entry[self.name]) for curr_entry in batch]
        mzs = pad_sequence(mzs, batch_first=True, padding_value=SpectraFeature.PAD)

        return mzs.unsqueeze(-1)

    def get_dim(self):
        """
        Return the feature dimension per peak.

        Returns
        -------
        int
            Always ``1`` (a single scalar m/z value per peak).
        """
        return 1

class PeakIntensityFeature(GenericFeature):
    """
    Per-peak intensity feature read directly from the spectrum metadata TSV.

    Reads the comma-separated ``intensities`` column for each spectrum.
    Values are returned as-is without normalization.

    Parameters
    ----------
    name : str
        Unique identifier for this feature.
    """

    def __init__(self, name):
        super().__init__(name)
        self.USE_FORMULA = False

    def store_data(self, spec_id, data_collection):
        """
        Load and parse raw intensity values from the metadata TSV.

        Parameters
        ----------
        spec_id : str
            Spectrum identifier.
        data_collection : DataCollection
            Provides the metadata TSV and the spec-id-to-row index map.

        Returns
        -------
        numpy.ndarray
            Raw intensity values as a float array.
        """
        row_i = data_collection.get_data(DataCollection.SPECID_TSV_ROW_KEY)[spec_id]
        spec_row = data_collection.get_data(DataCollection.DATA_TSV_KEY).iloc[row_i]

        intens = spec_row['intensities']
        intens = np.array(intens.split(',')).astype(float)

        return intens

    def get_entry(self, spec_id, curr_intens):
        """
        Return stored intensity values unchanged.

        Parameters
        ----------
        spec_id : str
            Spectrum identifier (unused; present for interface consistency).
        curr_intens : numpy.ndarray
            Raw intensity array returned by ``store_data``.

        Returns
        -------
        numpy.ndarray
            Intensity values, unmodified.
        """
        return curr_intens

    def collate(self, batch):
        """
        Collate intensity arrays from a batch into a padded tensor.

        Parameters
        ----------
        batch : list of dict
            Each dict is a dataset entry containing the key ``self.name`` with
            the intensity array from ``get_entry``.

        Returns
        -------
        torch.Tensor, shape (batch_size, max_peaks, 1)
            Padded intensity tensor with a trailing feature dimension.
        """
        intensities = [torch.FloatTensor(curr_entry[self.name]) for curr_entry in batch]
        intensities = pad_sequence(intensities, batch_first=True, padding_value=SpectraFeature.PAD)

        return intensities.unsqueeze(-1)

    def get_dim(self):
        """
        Return the feature dimension per peak.

        Returns
        -------
        int
            Always ``1`` (a single scalar intensity value per peak).
        """
        return 1


class PeakFormulaMZFeature(GenericFeature):
    """
    Per-peak m/z feature sourced from subformula data rather than the TSV.

    Setting ``USE_FORMULA = True`` signals ``SpectraFeature`` to pass the
    subformula m/z array directly to ``store_data``, bypassing the raw
    spectrum TSV. Values are normalized to ``[0, 1]`` by ``max_mz`` at
    retrieval time.

    Parameters
    ----------
    name : str
        Unique identifier for this feature.
    max_mz : float
        Maximum m/z value used for normalization.
    """

    def __init__(self, name, max_mz):
        super().__init__(name)
        self.max_mz = max_mz
        self.USE_FORMULA = True

    def store_data(self, spec_id, mz_feature, data_collection):
        """
        Pass through the pre-computed subformula m/z array for caching.

        Parameters
        ----------
        spec_id : str
            Spectrum identifier (unused; present for interface consistency).
        mz_feature : numpy.ndarray
            m/z array already extracted from the subformula data by
            ``SpectraFeature._get_subformula``.
        data_collection : DataCollection
            Unused; present for interface consistency.

        Returns
        -------
        numpy.ndarray
            The ``mz_feature`` array, unchanged.
        """
        return mz_feature

    def get_entry(self, spec_id, curr_mzs):
        """
        Normalize stored subformula m/z values.

        Parameters
        ----------
        spec_id : str
            Spectrum identifier (unused; present for interface consistency).
        curr_mzs : numpy.ndarray
            Raw m/z array returned by ``store_data``.

        Returns
        -------
        numpy.ndarray
            m/z values normalized by ``max_mz``.
        """
        return curr_mzs/self.max_mz

    def collate(self, batch):
        """
        Collate normalized subformula m/z arrays into a padded tensor.

        Parameters
        ----------
        batch : list of dict
            Each dict is a dataset entry containing the key ``self.name`` with
            the normalized m/z array from ``get_entry``.

        Returns
        -------
        torch.Tensor, shape (batch_size, max_peaks, 1)
            Padded m/z tensor with a trailing feature dimension.
        """
        mzs = [torch.FloatTensor(curr_entry[self.name]) for curr_entry in batch]
        mzs = pad_sequence(mzs, batch_first=True, padding_value=SpectraFeature.PAD)

        return mzs.unsqueeze(-1)

    def get_dim(self):
        """
        Return the feature dimension per peak.

        Returns
        -------
        int
            Always ``1`` (a single scalar m/z value per peak).
        """
        return 1

class PeakFormulaIntensityFeature(GenericFeature):
    """
    Per-peak intensity feature sourced from subformula data rather than the TSV.

    Setting ``USE_FORMULA = True`` signals ``SpectraFeature`` to pass the
    subformula intensity array directly to ``store_data``, bypassing the raw
    spectrum TSV. Values are returned without normalization.

    Parameters
    ----------
    name : str
        Unique identifier for this feature.
    """

    def __init__(self, name):
        super().__init__(name)
        self.USE_FORMULA = True

    def store_data(self, spec_id, intens_feature, data_collection):
        """
        Pass through the pre-computed subformula intensity array for caching.

        Parameters
        ----------
        spec_id : str
            Spectrum identifier (unused; present for interface consistency).
        intens_feature : numpy.ndarray
            Intensity array already extracted from the subformula data by
            ``SpectraFeature._get_subformula``.
        data_collection : DataCollection
            Unused; present for interface consistency.

        Returns
        -------
        numpy.ndarray
            The ``intens_feature`` array, unchanged.
        """
        return intens_feature

    def get_entry(self, spec_id, curr_intens):
        """
        Return stored subformula intensity values unchanged.

        Parameters
        ----------
        spec_id : str
            Spectrum identifier (unused; present for interface consistency).
        curr_intens : numpy.ndarray
            Intensity array returned by ``store_data``.

        Returns
        -------
        numpy.ndarray
            Intensity values, unmodified.
        """
        return curr_intens

    def collate(self, batch):
        """
        Collate subformula intensity arrays from a batch into a padded tensor.

        Parameters
        ----------
        batch : list of dict
            Each dict is a dataset entry containing the key ``self.name`` with
            the intensity array from ``get_entry``.

        Returns
        -------
        torch.Tensor, shape (batch_size, max_peaks, 1)
            Padded intensity tensor with a trailing feature dimension.
        """
        intensities = [torch.FloatTensor(curr_entry[self.name]) for curr_entry in batch]
        intensities = pad_sequence(intensities, batch_first=True, padding_value=SpectraFeature.PAD)

        return intensities.unsqueeze(-1)

    def get_dim(self):
        """
        Return the feature dimension per peak.

        Returns
        -------
        int
            Always ``1`` (a single scalar intensity value per peak).
        """
        return 1
        
class PeakFormulaFeature(GenericFeature):
    """
    Per-peak molecular formula feature sourced from subformula data.

    Converts each peak's formula string into a normalized element-count vector
    of length ``len(element_list)``. Setting ``USE_FORMULA = True`` signals
    ``SpectraFeature`` to pass the subformula formula array directly to
    ``store_data``.

    Parameters
    ----------
    name : str
        Unique identifier for this feature.
    element_list : list of str
        Ordered element symbols that define the vector encoding
        (e.g. ``['H', 'C', 'O', 'N', ...]``).
    element_norm_dict : dict[str, float]
        Maps each element symbol to its normalization constant; element counts
        are divided by these values to produce ``[0, 1]`` outputs.
    """

    def __init__(self, name, element_list, element_norm_dict):
        super().__init__(name)
        self.element_list = element_list
        self.element_norms = np.array([element_norm_dict[ele] for ele in element_list])
        self.USE_FORMULA = True

    def store_data(self, spec_id, formulas, data_collection):
        """
        Pass through the pre-computed subformula formula array for caching.

        Parameters
        ----------
        spec_id : str
            Spectrum identifier (unused; present for interface consistency).
        formulas : numpy.ndarray of str
            Array of formula strings extracted from subformula data by
            ``SpectraFeature._get_subformula``.
        data_collection : DataCollection
            Unused; present for interface consistency.

        Returns
        -------
        numpy.ndarray of str
            The ``formulas`` array, unchanged.
        """
        return formulas

    def get_entry(self, spec_id, curr_formulas):
        """
        Convert formula strings to a normalized element-count matrix.

        Each formula string is parsed with a regex, element counts are
        accumulated into a vector, then divided by ``element_norms``.

        Parameters
        ----------
        spec_id : str
            Spectrum identifier (unused; present for interface consistency).
        curr_formulas : numpy.ndarray of str
            Array of formula strings returned by ``store_data``.

        Returns
        -------
        numpy.ndarray, shape (n_peaks, n_elements)
            Element counts per peak, normalized to ``[0, 1]`` by
            ``element_norms``.
        """
        formula_vector = np.zeros((len(curr_formulas), len(self.element_list)))
        ele_to_idx = {ele:i for i,ele in enumerate(self.element_list)}

        for i,formula in enumerate(curr_formulas):
            for (e, ct) in re.findall('([A-Z][a-z]*)([0-9]*)', formula):
                ct = 1 if ct == "" else int(ct)

                if e not in ele_to_idx:
                    continue

                formula_vector[i][ele_to_idx[e]] += ct

        formula_vector = formula_vector / self.element_norms.reshape((1, -1))
        return formula_vector

    def collate(self, batch):
        """
        Collate normalized formula vectors from a batch into a padded tensor.

        Parameters
        ----------
        batch : list of dict
            Each dict is a dataset entry containing the key ``self.name`` with
            the formula matrix from ``get_entry``.

        Returns
        -------
        torch.Tensor, shape (batch_size, max_peaks, n_elements)
            Padded formula tensor.
        """
        formulas = [torch.FloatTensor(curr_entry[self.name]) for curr_entry in batch]
        formulas = pad_sequence(formulas, batch_first=True, padding_value=SpectraFeature.PAD)

        return formulas

    def get_dim(self):
        """
        Return the feature dimension per peak.

        Returns
        -------
        int
            Number of elements in ``element_list`` (one value per element per
            peak).
        """
        return len(self.element_list)

class MoleculeFeature(GenericFeature):
    """
    Feature extractor for molecules, grouping node, edge, and graph-level
    features into named categories.

    A DGL bigraph is constructed fresh at
    retrieval time via ``get_entry``; structural features are precomputed and
    cached by ``store_data``.

    Parameters
    ----------
    name : str
        Unique identifier for this feature extractor.
    node_features : GenericFeature or FeatureGroup or None
        Feature descriptor(s) for per-atom (node) features.
    edge_features : GenericFeature or FeatureGroup or None
        Feature descriptor(s) for per-bond (edge) features.
    graph_features : GenericFeature or FeatureGroup or None
        Feature descriptor(s) for whole-molecule (graph-level) features.

    Class Attributes
    ----------------
    MOL_KEY : str
        Key used to store the DGL graph in dataset entry dicts.
    SMILE_KEY : str
        Key used to store the SMILES string in dataset entry dicts.
    """

    MOL_KEY = 'mol'
    SMILE_KEY = 'smile'

    def __init__(self, name, node_features, edge_features, graph_features):
        super().__init__(name)
        self.node_features = node_features
        self.edge_features = edge_features
        self.graph_features = graph_features

    def store_data(self, smile, mol, data_collection):
        """
        Compute and yield per-feature-name tensors for a single molecule.

        Iterates over node, edge, and graph feature groups in order, yielding
        ``(name, tensor)`` pairs that the dataset uses in constructor to cache in dataset object

        Parameters
        ----------
        smile : str
            SMILES string of the molecule.
        mol : rdkit.Chem.Mol
            RDKit molecule object.
        data_collection : DataCollection
            Provides any auxiliary data needed by sub-features.

        Yields
        ------
        name : str
            The sub-feature name.
        feat : any
            The computed feature value (tensor or array).
        """
        if self.node_features is None:
            pass
        else:
            feat_list = self.node_features.feat_list if type(self.node_features) == FeatureGroup else [self.node_features]
            for node_feature in feat_list:
                node_feat = node_feature.store_data(smile, mol, data_collection)
                yield node_feature.name, node_feat

        if self.edge_features is None:
            pass
        else:
            feat_list = self.edge_features.feat_list if type(self.edge_features) == FeatureGroup else [self.edge_features]
            for edge_feature in feat_list:
                edge_feat = edge_feature.store_data(smile, mol, data_collection)
                yield edge_feature.name, edge_feat

        if self.graph_features is None:
            pass
        else:
            graph_feat = self.graph_features.store_data(smile, mol, data_collection)
            yield self.graph_features.name, graph_feat

    def get_entry(self, smile, mol, curr_mol_data):
        """
        Yield a DGL graph and per-feature-name tensors from a cached molecule entry.

        Constructs a DGL bigraph from ``mol`` and then yields node, edge, and
        graph features from the pre-cached data.

        Parameters
        ----------
        smile : str
            SMILES string of the molecule.
        mol : rdkit.Chem.Mol
            RDKit molecule object used to build the DGL graph.
        curr_mol_data : dict
            Cached feature dict for this molecule keyed by sub-feature name,
            as stored by ``store_data``.

        Yields
        ------
        name : str
            The sub-feature name, or ``MoleculeFeature.MOL_KEY`` for the graph.
        feat : any
            The DGL graph or feature tensor retrieved from the cache.
        """
        g = chemutils.mol_to_bigraph(mol, node_featurizer=None, edge_featurizer=None,
                                     add_self_loop=True, num_virtual_nodes=0, canonical_atom_order=False)
        yield MoleculeFeature.MOL_KEY, g

        if self.node_features is not None:
            feat_list = self.node_features.feat_list if type(self.node_features) == FeatureGroup else [self.node_features]
            for node_feature in feat_list:
                curr_node = curr_mol_data[node_feature.name] if node_feature.name in curr_mol_data else None
                node_feat = node_feature.get_entry(smile, mol, curr_node)
                yield node_feature.name, node_feat

        if self.edge_features is not None:
            feat_list = self.edge_features.feat_list if type(self.edge_features) == FeatureGroup else [self.edge_features]
            for edge_feature in feat_list:
                curr_edge = curr_mol_data[edge_feature.name] if edge_feature.name in curr_mol_data else None
                edge_feat = edge_feature.get_entry(smile, mol, curr_edge)
                yield edge_feature.name, edge_feat

        if self.graph_features is not None:
            feat_list = self.graph_features.feat_list if type(self.graph_features) == FeatureGroup else [self.graph_features]
            for graph_feature in feat_list:
                curr_graph = curr_mol_data[graph_feature.name] if graph_feature.name in curr_mol_data else None
                graph_feat = graph_feature.get_entry(smile, mol, curr_graph)
                yield graph_feature.name, graph_feat

    def collate(self, batch):
        """
        Collate a list of dataset entries into a ``MolBatch``.

        Parameters
        ----------
        batch : list of dict
            Each dict is a dataset ``__getitem__`` entry containing the keys
            produced by ``get_entry`` plus ``MoleculeFeature.SMILE_KEY`` and
            ``MoleculeFeature.MOL_KEY``.

        Returns
        -------
        MolBatch
            Batched DGL graph and node, edge, and graph feature tensors (or
            dicts of tensors when the corresponding feature is a
            ``FeatureGroup``).
        """
        smiles = [curr_entry[MoleculeFeature.SMILE_KEY] for curr_entry in batch]
        dgl_batch = dgl.batch([curr_entry[MoleculeFeature.MOL_KEY] for curr_entry in batch])

        if self.node_features is None:
            node_features = None
        elif type(self.node_features) == FeatureGroup:
            node_features = {f.name: f.collate(batch) for f in self.node_features.feat_list}
        else:
            node_features = self.node_features.collate(batch)

        if self.edge_features is None:
            edge_features = None
        elif type(self.edge_features) == FeatureGroup:
            edge_features = {f.name: f.collate(batch) for f in self.edge_features.feat_list}
        else:
            edge_features = self.edge_features.collate(batch)

        if self.graph_features is None:
            graph_features = None
        elif type(self.graph_features) == FeatureGroup:
            graph_features = {f.name: f.collate(batch) for f in self.graph_features.feat_list}
        else:
            graph_features = self.graph_features.collate(batch)

        return MolBatch(smiles, dgl_batch, node_features, edge_features, graph_features)

    def get_dim(self):
        """
        Return the output dimensionality of each active feature group.

        Returns
        -------
        dict[str, int]
            Maps ``'node'``, ``'edge'``, and/or ``'graph'`` to their
            respective output dimensions for each non-``None`` feature group.
        """
        dims = {}
        if self.node_features is not None:
            dims['node'] = self.node_features.get_dim()
        if self.edge_features is not None:
            dims['edge'] = self.edge_features.get_dim()
        if self.graph_features is not None:
            dims['graph'] = self.graph_features.get_dim()
        return dims

    def is_complete(self) -> bool:
        """
        Return whether all active sub-features are fully configured.

        Returns
        -------
        bool
            ``True`` if every non-``None`` sub-feature reports
            ``is_complete() == True``, ``False`` otherwise.
        """
        curr_completed = True
        if self.node_features is not None:
            curr_completed = curr_completed and self.node_features.is_complete()
        if self.edge_features is not None:
            curr_completed = curr_completed and self.edge_features.is_complete()
        if self.graph_features is not None:
            curr_completed = curr_completed and self.graph_features.is_complete()

        return curr_completed

class DGLNodeFeature(GenericFeature):
    """
    Per-atom (node) feature extractor for DGLLife specific atom features, using a pre-defined set of thsoe featuers.

    Parameters
    ----------
    name : str
        Unique identifier for this feature.
    element_list : list of str
        Ordered element symbols used for the atom-type one-hot encoding.
        An extra ``unknown`` bucket is appended automatically.
    """

    def __init__(self, name, element_list):
        super().__init__(name)
        self.element_list = list(element_list)

        def atom_bond_type_one_hot(atom):
            bs = atom.GetBonds()
            if len(bs) == 0:
                return [False for i in range(4)]
            else:
                bt = np.array([chemutils.bond_type_one_hot(b) for b in bs])
                return [any(bt[:, i]) for i in range(bt.shape[1])]

        def atom_type_one_hot(atom):
            ele_list_copy = [ele for ele in self.element_list]
            return chemutils.atom_type_one_hot(
                atom, allowable_set=ele_list_copy, encode_unknown=True
            )

        self._atom_featurizer_funs = chemutils.ConcatFeaturizer([
            chemutils.atom_mass,
            atom_type_one_hot,
            atom_bond_type_one_hot,
            chemutils.atom_degree_one_hot,
            chemutils.atom_total_degree_one_hot,
            chemutils.atom_explicit_valence_one_hot,
            chemutils.atom_implicit_valence_one_hot,
            chemutils.atom_hybridization_one_hot,
            chemutils.atom_total_num_H_one_hot,
            chemutils.atom_formal_charge_one_hot,
            chemutils.atom_num_radical_electrons_one_hot,
            chemutils.atom_is_aromatic_one_hot,
            chemutils.atom_is_in_ring_one_hot,
            chemutils.atom_chiral_tag_one_hot
        ])

        probe_mol = Chem.MolFromSmiles('CC')
        probe_feat = self._atom_featurizer_funs(next(probe_mol.GetAtoms()))

        self._atom_featurizer_funs = chemutils.BaseAtomFeaturizer({"h": self._atom_featurizer_funs})

        self.dim = len(probe_feat)

    def get_featurizer(self):
        """
        Return a ``BaseAtomFeaturizer`` wrapping the internal featurizer.

        Returns
        -------
        dgllife.utils.BaseAtomFeaturizer
            Featurizer keyed under ``'h'``, suitable for passing to
            ``dgllife`` graph construction utilities.
        """
        return self._atom_featurizer_funs

    def store_data(self, smile, mol, data_collection):
        """
        No-op; node features are computed on-the-fly in ``get_entry``.

        Parameters
        ----------
        smile : str
            SMILES string (unused).
        mol : rdkit.Chem.Mol
            RDKit molecule object (unused).
        data_collection : DataCollection
            Unused; present for interface consistency.

        Returns
        -------
        None
        """
        return None

    def get_entry(self, smile, mol, curr_node_data):
        """
        Compute per-atom feature vectors for a molecule.

        Parameters
        ----------
        smile : str
            SMILES string (unused; present for interface consistency).
        mol : rdkit.Chem.Mol
            RDKit molecule whose atoms are featurized.
        curr_node_data : any
            Unused; present for interface consistency (``store_data`` returns
            ``None`` for this feature).

        Returns
        -------
        numpy.ndarray, shape (n_atoms, dim)
            Concatenated atom feature vectors for all atoms in ``mol``.
        """
        #node_feats = np.array([self._atom_featurizer_funs(atom) for atom in mol.GetAtoms()])
        #return node_feats
        node_feats = self._atom_featurizer_funs(mol)

        return node_feats['h']

    def collate(self, batch):
        """
        Collate per-atom feature arrays from a batch into a single tensor.

        DGL batching concatenates nodes across graphs rather than padding, so
        this method uses concatenates across all nodes to join all nodes togethor into one big batch of all nodes in the batch

        Parameters
        ----------
        batch : list of dict
            Each dict is a dataset entry containing the key ``self.name`` with
            the node feature array from ``get_entry``.

        Returns
        -------
        torch.Tensor, shape (total_atoms, dim)
            Node features for all atoms across all molecules in the batch.
        """
        node_feats = [torch.FloatTensor(curr_entry[self.name]) for curr_entry in batch]
        return torch.cat(node_feats, dim=0)

    def get_dim(self):
        """
        Return the feature dimension per atom.

        Returns
        -------
        int
            Length of the concatenated atom feature vector, probed at
            construction time.
        """

        return self.dim


class DGLEdgeFeature(GenericFeature):
    """
    Per-bond (edge) feature extractor for DGLLife specific atom features, using a pre-defined set of thsoe featuers.


    Parameters
    ----------
    name : str
        Unique identifier for this feature.
    """

    def __init__(self, name):
        super().__init__(name)

        self._bond_featurizer_funs = chemutils.ConcatFeaturizer([chemutils.bond_type_one_hot])

        probe_mol = Chem.MolFromSmiles('CC')
        probe_feat = self._bond_featurizer_funs(next(probe_mol.GetBonds()))

        self._bond_featurizer_funs = chemutils.BaseBondFeaturizer(
            featurizer_funcs={'h': self._bond_featurizer_funs},
            self_loop=True
        )

        self.dim = len(probe_feat)

    def get_featurizer(self):
        """
        Return a ``BaseBondFeaturizer`` wrapping the internal featurizer.

        Returns
        -------
        dgllife.utils.BaseBondFeaturizer
            Featurizer keyed under ``'h'`` with ``self_loop=True``, suitable
            for passing to ``dgllife`` graph construction utilities.
        """

        return self._bond_featurizer_funs

    def store_data(self, smile, mol, data_collection):
        """
        No-op; edge features are computed on-the-fly in ``get_entry``.

        Parameters
        ----------
        smile : str
            SMILES string (unused).
        mol : rdkit.Chem.Mol
            RDKit molecule object (unused).
        data_collection : DataCollection
            Unused; present for interface consistency.

        Returns
        -------
        None
        """
        return None

    def get_entry(self, smile, mol, curr_edge_data):
        """
        Compute per-bond feature vectors for a molecule.

        Parameters
        ----------
        smile : str
            SMILES string (unused; present for interface consistency).
        mol : rdkit.Chem.Mol
            RDKit molecule whose bonds are featurized.
        curr_edge_data : any
            Unused; present for interface consistency (``store_data`` returns
            ``None`` for this feature).

        Returns
        -------
        numpy.ndarray, shape (n_bonds, dim)
            Concatenated bond feature vectors for all bonds in ``mol``.
        """
        #bond_feats = np.array([self._bond_featurizer_funs(bond) for bond in mol.GetBonds()])
        #bond_feats = np.repeat(bond_feats, 2, axis=0)
        #bond_feats = np.vstack([bond_feats, np.zeros((mol.GetNumAtoms(), bond_feats.shape[1]))])

        #return bond_feats
        bond_feats = self._bond_featurizer_funs(mol)['h']
        return bond_feats

    def collate(self, batch):
        """
        Collate per-bond feature arrays from a batch into a single tensor.

        DGL batching concatenates edges across graphs rather than padding, so
        this method uses concatenates across all nodes to join all edges togethor into one big batch of all edges in the batch

        Parameters
        ----------
        batch : list of dict
            Each dict is a dataset entry containing the key ``self.name`` with
            the edge feature array from ``get_entry``.

        Returns
        -------
        torch.Tensor, shape (total_bonds, dim)
            Edge features for all bonds across all molecules in the batch.
        """
        edge_feats = [torch.FloatTensor(curr_entry[self.name]) for curr_entry in batch]
        return torch.cat(edge_feats, dim=0)

    def get_dim(self):
        """
        Return the feature dimension per bond.

        Returns
        -------
        int
            Length of the concatenated bond feature vector, probed at
            construction time.
        """
        return self.dim


class RepresentationFeature(GenericFeature):
    """
    Placeholder feature for representations produced by an external model.
    Dimensionality is optimal at construction and can be set by model which produces representation corresponding to feature to assign dim later

    Parameters
    ----------
    name : str
        Unique identifier for this feature.
    dim : int or None, optional
        Dimensionality of the representation vector. ``None`` until assigned.
    """

    def __init__(self, name, dim=None):
        super().__init__(name)
        self.dim = dim

    def store_data(self, **kwargs):
        """
        No-op; representations are supplied externally, not stored from data.

        Returns
        -------
        None
        """
        return None

    def get_dim(self):
        """
        Return the representation dimensionality.

        Returns
        -------
        int or None
            The value of ``dim`` set at construction or assigned afterwards.
        """
        return self.dim

    def is_complete(self):
        """
        Return whether the representation dimension has been set.

        Returns
        -------
        bool
            ``True`` if ``dim`` is not ``None``, ``False`` otherwise.
        """
        return self.dim != None

class FeatureGroup(GenericFeature):
    """
    A named collection of ``GenericFeature`` instances treated as one unit.

    Used to group multiple sub-features under a single key so that
    ``SpectraFeature`` and ``MoleculeFeature`` can dispatch them together.

    Parameters
    ----------
    name : str
        Unique identifier for this feature group.
    feat_list : list of GenericFeature
        Ordered sub-features belonging to this group.
    """

    def __init__(self, name, feat_list):
        super().__init__(name)
        self.feat_list = feat_list

    def get_dim(self):
        """
        Return the total output dimension of all sub-features combined.

        Returns
        -------
        int
            Sum of ``get_dim()`` across all features in ``feat_list``.
        """
        dim = 0
        for feat in self.feat_list:
            dim += feat.get_dim()

        return dim

    def is_complete(self):
        """
        Return whether every sub-feature in the group is fully configured.

        Returns
        -------
        bool
            ``True`` if all features in ``feat_list`` return ``True`` from
            ``is_complete()``, ``False`` otherwise.
        """
        return all([feat.is_complete() for feat in self.feat_list])

def concat_feature(name, feature_list):
    """
    Flatten a list of features and ``FeatureGroup`` instances into a single
    ``FeatureGroup``.

    Existing ``FeatureGroup`` entries are unwrapped one level so the resulting
    group contains only individual ``GenericFeature`` instances. ``None``
    entries are silently skipped.

    Parameters
    ----------
    name : str
        Unique identifier for the resulting ``FeatureGroup``.
    feature_list : list of GenericFeature, FeatureGroup, or None
        Features to concatenate. ``FeatureGroup`` items are expanded into
        their constituent sub-features; ``None`` items are ignored.

    Returns
    -------
    FeatureGroup
        A new ``FeatureGroup`` whose ``feat_list`` contains all individual
        features from ``feature_list`` in order.
    """
    feat_list = []

    for feat in feature_list:
        if type(feat) == FeatureGroup:
            for subfeat in feat.feat_list:
                feat_list.append(subfeat)
        elif feat is None:
            continue
        else:
            feat_list.append(feat)

    return FeatureGroup(name, feat_list)

class MCSFeature(GenericFeature):
    """
    Namespace class holding key constants for MCS dataset entry dicts.

    Not intended to be instantiated directly. The ``REFERENCE`` and ``QUERY``
    class attributes are used as keys throughout the dataset and collate
    pipeline to identify the reference and query entries within each sample.

    Class Attributes
    ----------------
    REFERENCE : str
        Key for the reference molecule/spectrum sub-dict in a dataset entry.
    QUERY : str
        Key for the query spectrum sub-dict in a dataset entry.
    """

    QUERY = 'query'
    REFERENCE = 'reference'

    def __init__(self, name):
        super().__init__(name)

