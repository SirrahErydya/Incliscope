import numpy as np
import warnings


def get_normal_vector(particles):
    # Todo: This is Sebastian's calculation for the Normal Vector (?)
    # Todo: Needs verification
    disk_rad = particles["DiskRadius"]
    rad = np.linalg.norm(particles["Coordinates"], axis=1)
    inner_mask = rad < disk_rad
    #print(f"  particles within spin aperture: {sum(inner_mask)}")
    pos_inner = particles["Coordinates"][inner_mask][:, 0:3]
    vel_inner = particles["Velocities"][inner_mask][:, 0:3]
    mass_inner = particles["Masses"][inner_mask]
    sL = np.cross(pos_inner, vel_inner)
    Lvec = np.sum(mass_inner[:, np.newaxis] * sL, axis=0)
    spin = Lvec / np.linalg.norm(Lvec)
    return spin


def get_sampled_normal_vector(particles, sample_size=0.8):
    if sample_size >= 1.:
        return get_normal_vector(particles)
    sampled_particles = particles.copy()
    n_particles = len(particles['Coordinates'])
    indices = np.random.randint(0, n_particles, size=int(sample_size*n_particles))
    sampled_particles['Coordinates'] = particles['Coordinates'][indices]
    sampled_particles['Velocities'] = particles['Velocities'][indices]
    sampled_particles['Masses'] = particles['Masses'][indices]
    return get_normal_vector(sampled_particles)


def align_with_y(particles):
    aligned = particles.copy()
    normal = get_normal_vector(particles)
    pos = particles["Coordinates"][:, 0:3]
    vel = particles["Velocities"][:, 0:3]

    pos_rot = rotate_y(pos, -np.arctan2(normal[0], normal[2]) * 180.0 / np.pi)
    vel_rot = rotate_y(vel, -np.arctan2(normal[0], normal[2]) * 180.0 / np.pi)
    new_norm = rotate_y(np.array([normal]), -np.arctan2(normal[0], normal[2]) * 180.0 / np.pi)[0]

    aligned["Coordinates"] = pos_rot
    aligned["Velocities"] = vel_rot

    # Sanity Check:
    err = np.sum(np.abs(new_norm - get_normal_vector(aligned)))
    assert err < 1e-10
    return aligned


def get_inclination(particles, sample_size=1., plot=False):
    norm = get_sampled_normal_vector(particles, sample_size=sample_size)

    # Todo: Is it necessary to align the y axis? Right now, it jams my calculations
    #particles = align_with_y(particles)
    #new_norm = get_normal_vector(particles)

    # Sanity Check: Particles
    #err = np.sum(np.abs(new_norm - norm))
    #if err > 1e-10:
        #warnings.warn("Seems like these particles were not aligned to y-axis before.")
    inclination = np.arctan2(norm[1], norm[2]) * 180. / np.pi
    #if plot:
        #show_3d_plot(particles, norm, title="i = {0:.2f}".format(inclination))
    return inclination


def rotate_pointcloud(particles, angle, axis):
    new_particles = particles.copy()
    pos = particles["Coordinates"][:, 0:3]
    vel = particles["Velocities"][:, 0:3]

    if axis == 'pitch':
        rotate_axis = rotate_x
    elif axis == 'yawn':
        rotate_axis = rotate_y
    elif axis == 'roll':
        rotate_axis = rotate_z
    else:
        raise ValueError("Unknown rotation: ", axis)

    pos_rot = rotate_axis(pos, angle)
    vel_rot = rotate_axis(vel, angle)

    new_particles["Coordinates"] = pos_rot
    new_particles["Velocities"] = vel_rot

    return new_particles


def rotate_x(ar, angle):
    """Rotates the snapshot about the current x-axis by 'angle' degrees."""
    angle *= np.pi / 180
    mat = np.matrix(
        [
            [1, 0, 0],
            [0, np.cos(angle), -np.sin(angle)],
            [0, np.sin(angle), np.cos(angle)],
        ]
    )
    return np.array(np.dot(mat, ar.transpose()).transpose())


def rotate_y(ar, angle):
    """Rotates the snapshot about the current y-axis by 'angle' degrees."""
    angle *= np.pi / 180
    mat = np.matrix(
        [
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)],
        ]
    )
    return np.array(np.dot(mat, ar.transpose()).transpose())


def rotate_z(ar, angle):
    """Rotates the snapshot about the current z-axis by 'angle' degrees."""
    angle *= np.pi / 180
    mat = np.matrix(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )
    return np.array(np.dot(mat, ar.transpose()).transpose())


def find_half_light_radius(image, cx=64, cy=64):
    """
    fixed center (e.g., geometric center).

    Parameters:
    -----------
    image : numpy.ndarray
        128x128 greyscale image of a galaxy
    cx, cy : float
        Center coordinates (default: geometric center at 64, 64)

    Returns:
    --------
    float
        Radius in pixels containing 50% of total intensity
    """
    if image.shape != (128, 128):
        raise ValueError("Image must be 128x128 pixels")

    # Calculate distance from each pixel to center
    y_coords, x_coords = np.ogrid[:128, :128]
    distances = np.sqrt((x_coords - cx)**2 + (y_coords - cy)**2)

    # Flatten arrays for sorting
    flat_distances = distances.ravel()
    flat_intensities = image.ravel()

    # Sort by distance
    sorted_indices = np.argsort(flat_distances)
    sorted_distances = flat_distances[sorted_indices]
    sorted_intensities = flat_intensities[sorted_indices]

    # Calculate cumulative intensity
    cumulative_intensity = np.cumsum(sorted_intensities)
    total_intensity = cumulative_intensity[-1]

    if total_intensity == 0:
        raise ValueError("Image has zero total intensity")

    half_total = total_intensity * 0.5

    # Find radius where cumulative intensity reaches 50%
    idx = np.searchsorted(cumulative_intensity, half_total)

    if idx == 0:
        return sorted_distances[0]
    elif idx >= len(sorted_distances):
        return sorted_distances[-1]

    # Linear interpolation for more precise radius
    i1, i2 = idx - 1, idx
    c1, c2 = cumulative_intensity[i1], cumulative_intensity[i2]
    r1, r2 = sorted_distances[i1], sorted_distances[i2]

    # Interpolate to find exact radius
    fraction = (half_total - c1) / (c2 - c1)
    radius = r1 + fraction * (r2 - r1)

    return radius
