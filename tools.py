import numpy as np

def get_divergence(p, q):
    eps = 1e-16
    p, q = np.maximum(p, eps), np.maximum(q, eps)
    p /= p.sum()
    q /= q.sum()
    return (p * np.log(p/q)).sum()

def get_entropy(p):
    eps = 1e-16
    p = np.maximum(p, eps)
    p /= p.sum()
    return -1 * (p * np.log(p)).sum()

def get_diversity(p):
    return np.exp(get_entropy(p))

def get_joint_at_scales(data, spatial_scale:dict|None, demographic_scale:dict|None):
    """ 
    Return the joint distribution.

    Parameters:
        data : np.ndarray
            The original distribution
        spatial_scale : dict {idx: [row indices in data]} | None
            Indices of units to be aggregated. idx must go from 0 -> len(spatial_scale). If None, assume finest scale.
        demographic_scale : dict {idx: [col indices in data]} | None
            Indices of groups to be aggregatd. idx must go from 0 -> len(spatial_scale). If None, assume finest scale.
    
    Returns:
        joint : np.ndarray
    """
    if spatial_scale is None:
        agg_spatial = data.copy()
    else:
        agg_spatial = np.array(
            [data[spatial_scale[idx], :].sum(axis=0) for idx in range(len(spatial_scale))]
        )

    if demographic_scale is None:
        return agg_spatial

    return np.array(
        [agg_spatial[:, demographic_scale[idx]].sum(axis=1) for idx in range(len(demographic_scale))]
    ).T


def get_information_captured(joint):
    """
    Information captured is the population-weighted mean divergence of each unit's demography form the global.

    Parameters:
        joint : np.ndarray
    
    Returns:
        information : float
    """
    global_demography = joint.sum(axis=0)
    information = 0
    for row in joint:
        information += row.sum() * get_divergence(row/row.sum(), global_demography) 
    return information


def get_information_within_units(joint, spatial_scale):
    """ 
    Parameters:
        joint : np.ndarray
            Rows are locations, columns are demographic groups.
        spatial_scale : dict {idx: [row indices in joint]}
            idx must go from 0 -> len(spatial_scale).
    Returns:
        information : list
            information[i] is the information lost by aggregating to coarse unit i.
    """
    joint = joint.copy()
    
    information_within_units = []
    for idx in range(len(spatial_scale)):
        row_indices = spatial_scale[idx]
        
        region_demography = joint[row_indices, :].sum(axis=0)
        region_demography /= region_demography.sum()

        region_information = 0
        for row_idx in row_indices:
            row = joint[row_idx, :]
            row_weight = row.sum()
            row /= row_weight
            region_information += row_weight * get_divergence(row, region_demography)
        
        information_within_units.append(region_information)
    return information_within_units

def get_entropy_of_units(joint, spatial_scale):
    """ 
    Parameters:
        joint : np.ndarray
            Rows are locations, columns are demographic groups.
        spatial_scale : dict {idx: [row indices in joint]}
            idx must go from 0 -> len(spatial_scale).
    Returns:
        entropy : list
            entropy[i] is the entropy of coarse unit i.
    """
    joint = joint.copy()
    
    entropy = []
    for idx in range(len(spatial_scale)):
        row_indices = spatial_scale[idx]
        region_demography = joint[row_indices, :].sum(axis=0)
        region_demography /= region_demography.sum()
        entropy.append(get_entropy(region_demography))

    return entropy


def get_weight_of_units(joint, spatial_scale):
    """
    Parameters:
        joint : np.ndarray
            Rows are locations, columns are demographic groups.
        spatial_scale : dict {idx: [row indices in joint]}
            idx must go from 0 -> len(spatial_scale).
    Returns:
        weight : list
            weight[i] is the population of coarse unit i.
    """
    return [joint[spatial_scale[idx], :].sum() for idx in range(len(spatial_scale))]


def get_information_within_broadgroup(joint, demographic_scale):
    """ 
    Parameters:
        joint : np.ndarray
            Rows are locations, columns are demographic groups.
        demographic_scale : dict {idx: [col indices in joint]}
            idx must go from 0 -> len(demographic_scale).
    Returns:
        information : list
            information[i] is the information lost by aggregating to broad group i.
    """
    broad_joint = get_joint_at_scales(joint, spatial_scale=None, demographic_scale=demographic_scale)

    result = []

    for xtilde in range(0, len(demographic_scale)):
        r = 0
        indices = demographic_scale[xtilde]

        c = joint[:, indices].sum(axis=0)
        if c.sum() == 0:
            result.append(0)
            continue
        global_broad_to_fine = c / c.sum()

        for stilde in range(len(joint)):
            c = joint[stilde, indices].copy()
            if c.sum() == 0:
                r += 0
                continue
            region_broad_to_fine = c / c.sum()
            r += broad_joint[stilde, xtilde] * get_divergence(region_broad_to_fine, global_broad_to_fine)
        result.append(r)

    return result


        

    

