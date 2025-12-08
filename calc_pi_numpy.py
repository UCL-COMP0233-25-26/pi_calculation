"""A way to estimate the value of the pi constant using NumPy with MPI acceleration."""

import argparse
import timeit

import numpy as np
from mpi4py import MPI

from utils import format_time

def point_in_circle(x, y, radius=1):
    """
    Checks whether a point (x, y) is part of a circle with a set radius.

    example
    -------
    >>> point_in_circle(0, 0)
    True

    """
    return (x ** 2 + y ** 2) <= radius ** 2


def calculate_pi_timeit(points):
    """
    Wrapper function to build calculate_pi with a particular number of points
    and returns the function to be timed using MPI.
    """
    def calculate_pi():
        """
        Calculates an approximated value of pi by the Monte Carlo method using MPI.
        """
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
        
        # Distribute points across processes
        points_per_process = points // size
        local_points = points_per_process if rank < size - 1 else points - points_per_process * (size - 1)
        
        # Generate random points in the square [-1, 1] x [-1, 1]
        x = np.random.uniform(-1, 1, local_points)
        y = np.random.uniform(-1, 1, local_points)
        
        # Count points inside the circle locally
        local_inside = np.sum(point_in_circle(x, y, radius=1))
        
        # Gather results from all processes
        total_inside = comm.allreduce(local_inside, op=MPI.SUM)
        
        # Estimate pi: (points inside circle / total points) * 4
        pi_estimate = (total_inside / points) * 4
        return pi_estimate
    
    return calculate_pi


def command():
    """
    entry point of the script to accept arguments
    """

    parser = argparse.ArgumentParser(description="Calculates an approximate value of PI and how long it takes using NumPy with MPI",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--npoints', '-np', default=10_000, type=int, help="Number of random points to use")
    parser.add_argument('--number', '-n', default=100, type=int, help="Number of times to execute the calculations")
    parser.add_argument('--repeat', '-r', default=5, type=int, help="How many times to repeat the timer")

    arguments = parser.parse_args()

    calc_pi = calculate_pi_timeit(arguments.npoints)
    print(f"pi = {calc_pi()} (with {arguments.npoints})")
    result = timeit.repeat(calc_pi, number=arguments.number, repeat=arguments.repeat)
    best = min(result) / arguments.number
    print(f"{arguments.number} loops, best of {arguments.repeat}: {format_time(best)} per loop")


if __name__ == '__main__':
    command()
