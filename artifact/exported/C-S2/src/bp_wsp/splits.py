"""Fixed benchmark groups. Each scenario stays intact across solvers."""
SIZES=((4,2),(6,3),(8,4),(16,4),(32,8))
CORRECTNESS=SIZES[:3]
SCALABILITY=SIZES[3:]
