# Modifed by Craig Russell to work with sparse matrices


# __BEGIN_LICENSE__
#
# Copyright (C) 2010-2013 Stanford University.
# All rights reserved.
#
# __END_LICENSE__

import time

import numpy as np
from scipy.sparse.linalg import aslinearoperator

# from lflib.lightfield import LightField
# from lflib.imageio import save_image
# from lflib.linear_operators import LightFieldOperator, RegularizedNormalEquationLightFieldOperator

# ----------------------------------------------------------------------------------------
#                            RICHARDSON-LUCY SOLVER
# ----------------------------------------------------------------------------------------

def matrix_reconstruction(A, b, x0=None,
                          Rtol=1e-6, NE_Rtol=1e-6, max_iter=100,
                          sigmaSq=0.0, beta=0.0, verbose=True):
    '''
    Richardson-Lucy algorithm

    Ported from the RestoreTools MATLAB package available at:
    http://www.mathcs.emory.edu/~nagy/RestoreTools/

    Input: A  -  forward operator, [ nrays x nvoxels ]. Anything
                 scipy.sparse.linalg.aslinearoperator accepts (dense array,
                 sparse matrix, LinearOperator).
           b  -  Right hand side vector (any shape, flattened to nrays).

     Optional Intputs:

           x0      - initial guess (must be strictly positive); default is x0 = A.T*b
           sigmaSq - the square of the standard deviation for the
                     white Gaussian read noise (variance)
           beta    - Poisson parameter for background light level
           max_iter - integer specifying maximum number of iterations;
                      default is 100
           Rtol    - stopping tolerance for the relative residual,
                     norm(b - A*x)/norm(b)
                     default is 1e-6
           NE_Rtol - stopping tolerance for the relative residual,
                     norm(A.T*b - A.T*A*x)/norm(A.T*b)
                     default is 1e-6 (currently unused, see below)
           verbose - print per-iteration residuals

    Output:
          x  -  solution, 1-D float32 array of length nvoxels

    Original MATLAB code by J. Nagy, August, 2011

    References:
    [1]  B. Lucy.
        "An iterative method for the rectication of observed distributions."
         Astronomical Journal, 79:745-754, 1974.
    [2]  W. H. Richardson.
        "Bayesian-based iterative methods for image restoration.",
         J. Optical Soc. Amer., 62:55-59, 1972.
     [3]  C. R. Vogel.
        "Computational Methods for Inverse Problems",
        SIAM, Philadelphia, PA, 2002

    See docs/richardson_lucy.md for the update rule and why the
    normalisation is A.T*1 (not A.T*1 + 1).
    '''

    A = aslinearoperator(A)
    nrays = A.shape[0]
    nvoxels = A.shape[1]
    b = np.asarray(b, dtype=np.float64).ravel()

    # Pre-compute some values for use in stopping criteria below
    b_norm = np.linalg.norm(b)
    trAb = A.rmatvec(b)
    # Start the optimization from the initial volume of a focal stack.
    if x0 is not None:
        x = np.asarray(x0, dtype=np.float64).ravel()
    else:
        x = trAb

    Rnrm = np.zeros(max_iter+1)
    Xnrm = np.zeros(max_iter+1)
    NE_Rnrm = np.zeros(max_iter+1)

    eps = np.spacing(1)
    tau = np.sqrt(eps)
    sigsq = tau
    minx = x.min()

    # If initial guess has negative values, compensate
    if minx < 0:
        x = x - min(0, minx) + sigsq

    # Column sums of A. The original code added +1 here, which for a
    # normalised PSF (A.T*1 ~ 1) converges to x/2 -- see docs/richardson_lucy.md.
    # Floor at eps so voxels no ray sees do not divide by zero.
    normalization = np.maximum(A.rmatvec(np.ones(nrays)), eps)
    if verbose:
        print(normalization.min(), normalization.max())
    background = beta + sigmaSq
    c = A.matvec(x) + background
    b = b + sigmaSq

    for i in range(max_iter):
        tic = time.time()
        x_prev = x

        # STEP 1: RL Update step
        # Guard c so pixels where the model predicts zero do not blow up.
        v = A.rmatvec(b / np.maximum(c, eps))
        x = x_prev * v / normalization
        Ax = A.matvec(x)
        residual = b - Ax
        c = Ax + background

        # STEP 2: Compute residuals and check stopping criteria
        Rnrm[i] = np.linalg.norm(residual) / b_norm
        Xnrm[i] = np.linalg.norm(x - x_prev) / nvoxels
        #NE_Rnrm[i] = np.linalg.norm(trAb - A.rmatvec(Ax)) / trAb_norm # disabled for now to save on extra rmatvec

        toc = time.time()
        if verbose:
            print('\t--> [ RL Iteration %d   (%0.2f seconds) ] ' % (i, toc-tic))
            print('\t      Residual Norm: %0.10g               (tol = %0.12e)  ' % (Rnrm[i], Rtol))
            #print '\t         Error Norm: %0.4g               (tol = %0.2e)  ' % (NE_Rnrm[i], NE_Rtol)
            print('\t        Update Norm: %0.4g                              ' % (Xnrm[i]))

        # stop because residual satisfies ||b-A*x|| / ||b||<= Rtol
        if Rnrm[i] <= Rtol:
            break

        # stop because normal equations residual satisfies ||A'*b-A'*A*x|| / ||A'b||<= NE_Rtol
        #if NE_Rnrm[i] <= NE_Rtol:
        #    break

    return x.astype(np.float32)

#---------------------------------------------------------------------------------------

if __name__ == "__main__":
    pass
