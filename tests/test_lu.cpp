#include "linalg/lu.hpp"
#include "linalg/triangular.hpp"
#include <Eigen/Dense>
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main()
{
    constexpr double tol = 1e-12;

    // 1. Full 3x3 solve: Ax = b
    {
        Eigen::Matrix3d A;
        A << 2, 1, 1,
             4, 3, 3,
             8, 7, 9;

        Eigen::Vector3d b(4, 10, 24);
        Eigen::Vector3d expected_x(1, 1, 1);

        linalg::LUResult res = linalg::luDecomposition(A);

        // Verify factorization: L * U == A
        assert((res.L * res.U - A).norm() < tol);

        // Solve Ly = b, then Ux = y
        Eigen::VectorXd y = linalg::forwardSubstitution(res.L, b);
        Eigen::VectorXd x = linalg::backwardSubstitution(res.U, y);

        assert((x - expected_x).norm() < tol);
        assert((A * x - b).norm() < tol);

        std::cout << "[PASS] 3x3 full LU solve\n";
    }

    // 2. Full 4x4 solve with multiple right-hand sides
    {
        Eigen::Matrix4d A;
        A <<  1,  1,  0,  3,
              2,  1, -1,  1,
              3, -1, -1,  2,
             -1,  2,  3, -1;

        linalg::LUResult res = linalg::luDecomposition(A);
        assert((res.L * res.U - A).norm() < tol);

        Eigen::Vector4d expected_x1(1, 2, -1, 0);
        Eigen::Vector4d b1 = A * expected_x1;
        Eigen::VectorXd x1 = linalg::backwardSubstitution(res.U, linalg::forwardSubstitution(res.L, b1));
        assert((x1 - expected_x1).norm() < tol);

        // Reuse the SAME L and U for a second right-hand side
        Eigen::Vector4d expected_x2(-2, 0.5, 3, 1);
        Eigen::Vector4d b2 = A * expected_x2;
        Eigen::VectorXd x2 = linalg::backwardSubstitution(res.U, linalg::forwardSubstitution(res.L, b2));
        assert((x2 - expected_x2).norm() < tol);

        std::cout << "[PASS] 4x4 LU reuse across multiple RHS\n";
    }

    // 3. Non-square matrix should throw invalid_argument
    {
        Eigen::MatrixXd A = Eigen::MatrixXd::Random(2, 3);
        bool threw = false;
        try {
            linalg::luDecomposition(A);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
        std::cout << "[PASS] non-square guard\n";
    }

    // 4. Zero pivot should throw runtime_error
    {
        Eigen::Matrix2d A;
        A << 0, 1,
             1, 0;
        bool threw = false;
        try {
            linalg::luDecomposition(A);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);
        std::cout << "[PASS] zero-pivot guard\n";
    }

    std::cout << "All LU tests passed!\n";
    return 0;
}