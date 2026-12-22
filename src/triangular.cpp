#include "linalg/triangular.hpp"
#include <stdexcept>
#include <cmath>

namespace linalg
{
    Eigen::VectorXd forwardSubstitution(const Eigen::MatrixXd &A, const Eigen::VectorXd &b)
    {
        if (A.cols()!=A.rows())
        {
            throw std::invalid_argument("Matrix A must be square.");
        }
        if (A.cols()!=b.size())
        {
            throw std::invalid_argument("Dimension mismatch between A and b.");
        }
        Eigen::VectorXd x(b.size());

        for (Eigen::Index i = 0; i<A.cols(); i++)
        {
            if (std::abs(A(i,i))<1e-12) throw std::runtime_error("Matrix A is singular or nearly singular (zero diagonal pivot).");
            double sum = b(i);
            for (Eigen::Index j = 0; j<i; j++)
            {
                sum-=A(i,j)*x(j);
            }
            x(i) = sum/A(i,i);
        }
        return x;
    }

    Eigen::VectorXd backwardSubstitution(const Eigen::MatrixXd &A, const Eigen::VectorXd &b)
    {
        if (A.cols()!=A.rows())
        {
            throw std::invalid_argument("Matrix A must be square.");
        }
        if (A.cols()!=b.size())
        {
            throw std::invalid_argument("Dimension mismatch between A and b.");
        }
        Eigen::VectorXd x(b.size());

        for (Eigen::Index i = A.cols()-1; i>-1; i--)
        {
            if (std::abs(A(i,i))<1e-12) throw std::runtime_error("Matrix A is singular or nearly singular (zero diagonal pivot).");
            double sum = b(i);
            for (Eigen::Index j = A.cols()-1; j>i; j--)
            {
                sum-=A(i,j)*x(j);
            }
            x(i) = sum/A(i,i);
        }
        return x;
    }
}