import dgl

class CollateMCS:

    def __init__(self, device):
        self.device = device

    def __call__(self, batch):
        """
        Parameters:
        -----------
        batch : Iterable of dictionaries
        """

        ref_smiles = [curr_entry['ref_smile'] for curr_entry in batch]
        query_spec_ids = [curr_entry['query_spec_id'] for curr_entry in batch]
        ref_spec_ids = [curr_entry['ref_spec_id'] for curr_entry in batch]

        dgl_batch = dgl.batch([curr_entry['ref_mol'] for curr_entry in batch])
        
        return {
            'ref_smiles': ref_smiles,
            'ref_mol': dgl_batch, 
            'query_spec_ids': query_spec_ids,
            'ref_spec_ids': ref_spec_ids
        }
