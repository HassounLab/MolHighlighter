import dgl

class SpectraBatch:

    def __init__(self, spec_id, mz=None, intensity=None, formulas=None, flare_formulas=None, extra_peak_features=None):
        self.spec_id = spec_id
        self.mz = mz
        self.intensity = intensity
        self.formulas = formulas
        self.flare_formulas = flare_formulas
        self.extra_peak_features = extra_peak_features

        if mz is None or intensity is None:
            self.use_peaks = False
        else:
            self.use_peaks = True

        if formulas is None:
            self.use_subformula = False
        else:
            self.use_subformula = True


    def set_device(self, device):
        if self.use_peaks:
            self.mz = self.mz.to(device)
            self.intensity = self.intensity.to(device)
        if self.use_subformula:
            self.formulas = self.formulas.to(device)
            if self.flare_formulas is not None:
                self.flare_formulas = self.flare_formulas.to(device)

        if self.extra_peak_features is not None:
            self.extra_peak_featuers = self.extra_peak_featuers.to(device)

class MolBatch:

    def __init__(self, smiles, dgl_batch=None, extra_node_features=None):

        self.smiles = smiles
        self.dgl_batch = dgl_batch
        self.extra_node_features = extra_node_features

    def set_device(self, device):
        if self.dgl_batch is not None:
            self.dgl_batch = self.dgl_batch.to(device)

        if self.extra_node_features is not None:
            self.extra_node_features = self.extra_node_features.to(device)

# creates multiple copies of the same batch object, enabling batch running K copies of the same dgl batch object with different node featuers on each copy
class ReplicateMolBatch(MolBatch):

    def __init__(self, smiles, dgl_batch, K_copies, list_extra_node_features=None):
        # list_extra_node_features is tensor with dim0=K, for what new node featuers to put on each copy

        dgl_batch =  dgl.batch([dgl_batch]*K_copies)
        if list_extra_node_features is None:
            extra_node_features = list_extra_node_features
        else:
            extra_node_features = list_extra_node_features.reshape(list_extra_node_features.shape[0] * list_extra_node_features.shape[1], *list_extra_node_features.shape[2:])

        super(ReplicateMolBatch, self).__init__(smiles,  dgl_batch, extra_node_features)

        self.K_copies = K_copies

    def dereplicate(self, replicate_features):
        return replicate_features.reshape(self.K_copies, replicate_features.shape[0]//self.K_copies, *replicate_features.shape[1:])

    

class MCSBatch:

    def __init__(self, ref_mol_batch, ref_spec_batch, query_spec_batch):
        self.ref_mol_batch = ref_mol_batch
        self.ref_spec_batch = ref_spec_batch
        self.query_spec_batch = query_spec_batch

    def set_device(self, device):
        self.ref_mol_batch.set_device(device)
        self.ref_spec_batch.set_device(device)
        self.query_spec_batch.set_device(device)

class MCSMolBatch:

    def __init__(self, ref_mol_batch, query_mol_batch):
        self.ref_mol_batch = ref_mol_batch
        self.query_mol_batch = query_mol_batch

    def set_device(self, device):
        self.ref_mol_batch.set_device(device)
        self.query_mol_batch.set_device(device)
