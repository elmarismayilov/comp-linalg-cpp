#pragma once

#include <Eigen/Dense>

namespace linalg
{
    struct LUResult
    {
        Eigen::MatrixXd L;
        Eigen::MatrixXd U;
    };
    LUResult luDecomposition(const Eigen::MatrixXd& A);
}