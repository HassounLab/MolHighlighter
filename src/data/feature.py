class GenericFeature:

    def __init__(self, name):
        pass

    def store_data(self, datasets):
        pass

class SpectraFeature:
    def __init__(self, mz_features, intensity_features, formula_features, substructure_features, other_features):
        """
        Stores groups of per-peak features

        Groups features into main categories so that other functions that are designed to use specfic types of features in specific ways are able to. other_features represents any other per-peak features which do not require some specific mechanism for uniquely categorizing (i.e. intesnity features may be encoded by a seperate layer from m/z features, etc.)
        """

        pass

class GenericPeakFeature:

    def __init__(self, name):
        pass


#TODO: figure out some way to specify what data file to read from to get necessary data
class GenericSpectraMetadataFeature:
    """
    Feature specific to an entire spectra as a whole, not peak level features, but one per spectra
    """

    def __init__(self, name):
        pass

    def extract_data(self, spec_id, spec_row):
        pass

    def get_entry(self, spec_id): # specifies code to run, in __getitem__ of dataset object
        pass

    def collate(self, batch): # specifies how to collate a batch of data into a feature, when None collate is ignored for this feature
        pass

    def get_dim(self): # obtains dimensionality of this specific feature
        pass

class AdductFeature:
    def __init__(self):
        """
        Stores feature information for adducts
        """

        pass

    def extract_data(self, spec_id):
        """
        None, tells we dont need a specific storage for its data
        Otherwise, 
        """

        pass


"""
class MoleculeFeature:
    def __init__(self, node_features, edge_features, graph_features):
        pass

class GenericNodeFeature:
    def __init__(self, name):
        pass

class GenericEdgeFeature:
    def __init__(self, name):
        pass

class GenericGraphFeature:
    def __init__(self, name):
        pass

class MCSFeature:
    def __init__(self, name):
        pass
"""
