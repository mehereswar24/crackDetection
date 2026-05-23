from scipy.ndimage import distance_transform_edt

def compute_width_map(binary, skeleton):

    dist = distance_transform_edt(binary)

    width_map = skeleton * dist * 2

    return width_map