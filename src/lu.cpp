#include "linalg/lu.hpp"
#include <stdexcept>
#include <cmath>

namespace linalg
{
    LUResult luDecomposition(const Eigen::MatrixXd& A)
    {
        if (A.cols()!=A.rows()) throw std::invalid_argument("Matrix A must be square.");
        Eigen::MatrixXd U = A;
        Eigen::MatrixXd L = Eigen::MatrixXd::Identity(A.rows(), A.cols());
        for (Eigen::Index m=0; m<=U.rows()-2; m++)
        {
            if (std::abs(U(m,m))<1e-12) throw std::runtime_error("Matrix A is singular or nearly singular (zero diagonal pivot).");
            for (Eigen::Index r=m+1; r<=U.rows()-1; r++)
            {
                double l = U(r,m)/U(m,m);
                L(r,m) = l;
                U(r,m) = 0.0;
                for (Eigen::Index c=m+1; c<=U.cols()-1; c++)
                {
                    U(r,c) -= l*U(m,c);
                }
            }
        }
        return {L, U};
    }
}