import numpy as np



def sample_l_shape(N):
    """
    Sample N points uniformly along the boundary of the shifted L-shape
    corresponding to the shifted OBJ you posted (after centering).

    Returns:
        pts (ndarray[N,2]): (x,y) coordinates of boundary samples.
    """
    # Define the 8 key vertices manually (CCW order)
    verts = np.array([
        [-0.06, -0.085],    # Bottom left (small bar)
        [ 0.06, -0.085],    # Bottom right
        [ 0.060, -0.045],    # Right step up
        [-0.020, -0.045],    # Inner corner
        [-0.020,  0.085],    # Top right
        [-0.060,  0.085],    # Top left
        [-0.060, -0.085],    # Close back to start (optional for looping)
    ], dtype=np.float32)

    # Build edges as consecutive pairs
    edges = [(verts[i], verts[i+1]) for i in range(len(verts)-1)]

    # Compute lengths and perimeter
    lengths = [np.linalg.norm(b - a) for a, b in edges]
    perim = sum(lengths)

    # Allocate number of points per edge proportional to length
    counts = [max(1, int(np.round(N * l / perim))) for l in lengths]
    # Adjust to make total exactly N
    diff = sum(counts) - N
    if diff > 0:
        for _ in range(diff):
            idx = np.argmax(counts)
            counts[idx] -= 1
    elif diff < 0:
        for _ in range(-diff):
            idx = np.argmax(counts)
            counts[idx] += 1

    # Sample along edges
    pts = []
    for (a, b), c in zip(edges, counts):
        for k in range(c):
            α = k / c
            pts.append((1-α)*a + α*b)

    return np.stack(pts, axis=0)




def sample_u_shape(N):
    """
    Sample N points along the boundary of YOUR specific U-shaped object.
    """

    verts = np.array([
        [-0.09, -0.09],  # Bottom left outer
        [ 0.09, -0.09],  # Bottom right outer
        [ 0.09,  0.11],  # Top right outer
        [ 0.05,  0.11],  # Inner right corner
        [ 0.05, -0.05],  # Inner bottom right
        [-0.05, -0.05],  # Inner bottom left
        [-0.05,  0.11],  # Inner left corner
        [-0.09,  0.11],  # Top left outer
    ], dtype=np.float32)

    return sample_polygon_boundary(verts, N)



def sample_polygon_boundary(verts: np.ndarray, N: int):
    """
    Uniformly sample N points along the boundary of the CCW-ordered polygon verts (K×2).
    """
    # build edges
    edges = [(verts[i], verts[(i+1)%len(verts)]) for i in range(len(verts))]
    # lengths
    lengths = [np.linalg.norm(b-a) for a,b in edges]
    perim   = sum(lengths)
    # allocate counts
    counts = [max(1,int(round(N*l/perim))) for l in lengths]
    # fix rounding error
    diff = sum(counts) - N
    if diff>0:
        for _ in range(diff):
            i = np.argmax(counts); counts[i]-=1
    elif diff<0:
        for _ in range(-diff):
            i = np.argmax(counts); counts[i]+=1
    # sample along each edge
    pts = []
    for (a,b),c in zip(edges,counts):
        for k in range(c):
            alpha = k/c
            pts.append((1-alpha)*a + alpha*b)
    return np.stack(pts,axis=0)




def sample_m_shape(N):
    """Sample the footprint boundary of M_shape.obj in object coordinates."""
    verts = np.array([
        [-0.09,  0.07],
        [-0.09,  0.03],
        [-0.08,  0.03],
        [-0.08, -0.03],
        [-0.09, -0.03],
        [-0.09, -0.07],
        [-0.03, -0.07],
        [-0.03, -0.03],
        [-0.04, -0.03],
        [-0.04,  0.01],
        [ 0.00, -0.03],
        [ 0.04,  0.01],
        [ 0.04, -0.03],
        [ 0.03, -0.03],
        [ 0.03, -0.07],
        [ 0.09, -0.07],
        [ 0.09, -0.03],
        [ 0.08, -0.03],
        [ 0.08,  0.03],
        [ 0.09,  0.03],
        [ 0.09,  0.07],
        [ 0.04,  0.07],
        [ 0.00,  0.03],
        [-0.04,  0.07],
    ], dtype=np.float32)

    return sample_polygon_boundary(verts, N)


def sample_shape_boundary(shape, num_points=64):
    """Return object-frame boundary samples for a supported pushing object."""
    samplers = {"L": sample_l_shape, "M": sample_m_shape, "U": sample_u_shape}
    if shape not in samplers:
        raise ValueError(f"No boundary sampler for shape {shape!r}.")
    return samplers[shape](num_points)
