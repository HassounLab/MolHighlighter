import dgl
import torch
from src.data.batch import SpectraBatch, MolBatch, MCSBatch
from torch.nn.utils.rnn import pad_sequence
from src.data.feature import MCSFeature, MoleculeFeature, SpectraFeature


class CollateMCS:
    """
    Collate function for full MCS batches combining spectra and molecule data.

    Delegates collation to pluggable feature objects so that spectra and
    molecule representations can be swapped independently.

    Parameters
    ----------
    spectra_features : src.data.feature.SpectraFeature
        Feature handler with a ``collate`` method that produces a
        ``SpectraBatch`` from a list of dataset __getitem__ entires in batch
    molecule_features : src.data.feature.MoleculeFeature
        Feature handler with a ``collate`` method that produces a
        ``MolBatch`` from a list of dataset __getitem__ entires in the batch
    """

    def __init__(self, spectra_features: SpectraFeature, molecule_features: MoleculeFeature) -> None:
        self.spectra_features = spectra_features
        self.molecule_features = molecule_features

    def __call__(self, batch: list[dict]) -> MCSBatch:
        """
        Collate a list of dataset entries into an ``MCSBatch``.

        Parameters
        ----------
        batch : list of dict
            Each dict must contain keys ``MCSFeature.REFERENCE`` and
            ``MCSFeature.QUERY``, each mapping to a raw entry consumed
            by the respective feature handlers.

        Returns
        -------
        MCSBatch
            Batched reference molecule, reference spectra, and query spectra.
        """
        ref_spec_batch = self.spectra_features.collate([entry[MCSFeature.REFERENCE] for entry in batch])
        ref_mol_batch = self.molecule_features.collate([entry[MCSFeature.REFERENCE] for entry in batch])
        query_spec_batch = self.spectra_features.collate([entry[MCSFeature.QUERY] for entry in batch])

        return MCSBatch(ref_mol_batch, ref_spec_batch, query_spec_batch)

