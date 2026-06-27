from typing import Optional, Union

import torch
import dgl

class SpectraBatch:
    """
    A batch of mass spectra with optional m/z, intensity, and formula tensors.

    Parameters
    ----------
    spec_id : array-like
        Identifiers for each spectrum in the batch.
    mz : torch.Tensor or dict of torch.Tensor, optional
        Mass-to-charge ratio values, padding m/z peaks across all spectra in the batch
    intensity : torch.Tensor or dict of torch.Tensor, optional
        Intensity values corresponding to each m/z entry, padding intensity peaks across all spectra in the batch
    formulas : torch.Tensor or dict of torch.Tensor, optional
        Molecular formula encodings, each peak is encoded as vector count of formula elements (noramlized 0-1), padding formula peaks across all spectra in the batch
    """

    def __init__(
        self,
        spec_id: list,
        mz: Optional[Union[torch.Tensor, dict[str, torch.Tensor]]] = None,
        intensity: Optional[Union[torch.Tensor, dict[str, torch.Tensor]]] = None,
        formulas: Optional[Union[torch.Tensor, dict[str, torch.Tensor]]] = None,
    ) -> None:

        self.spec_id = spec_id
        self.mz = mz
        self.intensity = intensity
        self.formulas = formulas

    def set_device(self, device: Union[torch.device, str]) -> None:
        """
        Move all tensors in the batch to the specified device.

        Parameters
        ----------
        device : torch.device or str
            Target device (e.g. ``"cpu"``, ``"cuda:0"``).
        """

        if self.mz is not None:
            if isinstance(self.mz, dict):
                self.mz = {k: v.to(device) for k, v in self.mz.items()}  
            else: 
                self.mz = self.mz.to(device)

        if self.intensity is not None:
            if isinstance(self.intensity, dict):
                self.intensity = {k: v.to(device) for k, v in self.intensity.items()}  
            else: 
                self.intensity = self.intensity.to(device)

        if self.formulas is not None:
            if isinstance(self.formulas, dict):
                self.formulas = {k: v.to(device) for k, v in self.formulas.items()}  
            else: 
                self.formulas = self.formulas.to(device)

class MolBatch:
    """
    A batch of molecules with optional DGL graph and feature tensors.

    Parameters
    ----------
    smiles : list of str
        SMILES strings for each molecule in the batch.
    dgl_batch : dgl.DGLGraph, optional
        Batched DGL graph representing molecular structures.
    node_features : torch.Tensor or dict of torch.Tensor, optional
        Node-level features for each atom in the batched graph. Multiple features grouped in dictionary mapped by matching name by feature name.
    edge_features : torch.Tensor or dict of torch.Tensor, optional
        Edge-level features for each bond in the batched graph. Multiple features grouped in dictionary mapped by matching name by feature name.
    graph_features : torch.Tensor or dict of torch.Tensor, optional
        Graph-level (molecular) features for each molecule in the batch. Multiple features grouped in dictionary mapped by matching name by feature name.
    """

    def __init__(
        self,
        smiles: list[str],
        dgl_batch: Optional[dgl.DGLGraph] = None,
        node_features: Optional[Union[torch.Tensor, dict[str, torch.Tensor]]] = None,
        edge_features: Optional[Union[torch.Tensor, dict[str, torch.Tensor]]] = None,
        graph_features: Optional[Union[torch.Tensor, dict[str, torch.Tensor]]] = None,
    ) -> None:
        self.smiles = smiles
        self.dgl_batch = dgl_batch

        self.node_features = node_features
        self.edge_features = edge_features
        self.graph_features = graph_features

    def set_device(self, device: Union[torch.device, str]) -> None:
        """
        Move all tensors and the DGL graph in the batch to the specified device.

        Parameters
        ----------
        device : torch.device or str
            Target device (e.g. ``"cpu"``, ``"cuda:0"``).
        """
        if self.dgl_batch is not None:
            self.dgl_batch = self.dgl_batch.to(device)

        if self.node_features is not None:
            if isinstance(self.node_features, dict):
                self.node_features = {k: v.to(device) for k, v in self.node_features.items()}
            else:
                self.node_features = self.node_features.to(device)

        if self.edge_features is not None:
            if isinstance(self.edge_features, dict):
                self.edge_features = {k: v.to(device) for k, v in self.edge_features.items()}
            else:
                self.edge_features = self.edge_features.to(device)

        if self.graph_features is not None:
            if isinstance(self.graph_features, dict):
                self.graph_features = {k: v.to(device) for k, v in self.graph_features.items()}
            else:
                self.graph_features = self.graph_features.to(device)

class MCSBatch:
    """
    A batch for maximum common substructure (MCS) tasks, grouping a reference
    molecule batch with paired reference and query spectrum batches.

    Parameters
    ----------
    ref_mol_batch : MolBatch
        Batch of reference molecules.
    ref_spec_batch : SpectraBatch
        Batch of spectra corresponding to the reference molecules.
    query_spec_batch : SpectraBatch
        Batch of query spectra to compare against the reference spectra.
    """

    def __init__(self, ref_mol_batch: MolBatch, ref_spec_batch: SpectraBatch, query_spec_batch: SpectraBatch) -> None:

        self.ref_mol_batch = ref_mol_batch
        self.ref_spec_batch = ref_spec_batch
        self.query_spec_batch = query_spec_batch

    def set_device(self, device: Union[torch.device, str]) -> None:
        """
        Move all constituent batches to the specified device.

        Parameters
        ----------
        device : torch.device or str
            Target device (e.g. ``"cpu"``, ``"cuda:0"``).
        """

        self.ref_mol_batch.set_device(device)
        self.ref_spec_batch.set_device(device)
        self.query_spec_batch.set_device(device)

