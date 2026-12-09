import numpy as np

# L-shape parameters (must match URDF box dims)
W, H, t, h = 0.2, 0.3, 0.05, 0.05  # [m]
ρ = 1.0                            # mass per volume (you can scale later)

# Box A: horizontal bar
VA = W * t * h
mA = ρ * VA
rA = np.array([ W/2,  t/2, h/2])

# Box B: vertical bar
VB = t * H * h
mB = ρ * VB
rB = np.array([ t/2,  H/2, h/2])

# Composite mass & COM
M = mA + mB
COM = (mA*rA + mB*rB) / M

# Inertia of each box about its own center
def inertia_box(m, dx, dy, dz):
    # standard formula for cuboid about its centroid
    Ixx = m*(dy*dy + dz*dz)/12
    Iyy = m*(dx*dx + dz*dz)/12
    Izz = m*(dx*dx + dy*dy)/12
    return np.diag([Ixx, Iyy, Izz])

IA = inertia_box(mA, W, t, h)
IB = inertia_box(mB, t, H, h)

# Parallel axis: shift each to composite COM
def parallel_axis(I, m, r_vec, COM):
    d = r_vec - COM
    d2 = np.dot(d,d)
    return I + m*(d2*np.eye(3) - np.outer(d,d))

I_A_par = parallel_axis(IA, mA, rA, COM)
I_B_par = parallel_axis(IB, mB, rB, COM)

I_comp = I_A_par + I_B_par

print("total mass M =", M)
print("COM      =", COM)
print("Inertia =\n", I_comp)
