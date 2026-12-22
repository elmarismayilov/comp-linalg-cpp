#pragma once

#include <Eigen/Dense>

namespace linalg 
{
    Eigen::VectorXd forwardSubstitution(const Eigen::MatrixXd& A, const Eigen::VectorXd& b);
    Eigen::VectorXd backwardSubstitution(const Eigen::MatrixXd& A, const Eigen::VectorXd& b);
}