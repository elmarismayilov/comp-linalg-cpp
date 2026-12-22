#include "linalg/triangular.hpp"
#include <iostream>
#include <stdexcept>

int main() {
    int failed = 0;

    // 1. Hand-calculated 3x3 test
    std::cout << "Starting test 1...\n";
    Eigen::MatrixXd A(3, 3);
    A << 2, 0, 0,
         3, 4, 0,
         1, 2, 5;
    Eigen::VectorXd b(3);
    b << 2, 11, 20;

    Eigen::VectorXd x = linalg::forwardSubstitution(A, b);
    double residual = (A * x - b).norm();
    if (residual >= 1e-12) {
        std::cerr << "[FAIL] Test 1: residual = " << residual << "\n";
        failed++;
    }

    // 2. Test dimension mismatch throws
    std::cout << "Starting test 2...\n";
    Eigen::VectorXd b_wrong(2);
    b_wrong << 1, 2;
    bool threw_dim = false;
    try {
        linalg::forwardSubstitution(A, b_wrong);
    } catch (const std::invalid_argument&) {
        threw_dim = true;
    }
    if (!threw_dim) {
        std::cerr << "[FAIL] Test 2: expected invalid_argument for dimension mismatch\n";
        failed++;
    }

    // 3. Test zero diagonal pivot throws
    std::cout << "Starting test 3...\n";
    Eigen::MatrixXd A_singular(3, 3);
    A_singular << 2, 0, 0,
                  3, 0, 0,
                  1, 2, 5;
    bool threw_singular = false;
    try {
        linalg::forwardSubstitution(A_singular, b);
    } catch (const std::runtime_error&) {
        threw_singular = true;
    }
    if (!threw_singular) {
        std::cerr << "[FAIL] Test 3: expected runtime_error for zero diagonal pivot\n";
        failed++;
    }

    // 4. Backward substitution: hand-calculated 3x3 test
    std::cout << "Starting test 4...\n";
    Eigen::MatrixXd U(3, 3);
    U << 2, 3, 1,
         0, 4, 2,
         0, 0, 5;
    Eigen::VectorXd b_u(3);
    b_u << 11, 14, 15; // exact solution is x = [1, 2, 3]

    Eigen::VectorXd x_u = linalg::backwardSubstitution(U, b_u);
    double residual_u = (U * x_u - b_u).norm();
    if (residual_u >= 1e-12) {
        std::cerr << "[FAIL] Test 4: residual = " << residual_u << "\n";
        failed++;
    }

    // 5. Backward substitution: dimension mismatch throws
    std::cout << "Starting test 5...\n";
    bool threw_dim_u = false;
    try {
        linalg::backwardSubstitution(U, b_wrong);
    } catch (const std::invalid_argument&) {
        threw_dim_u = true;
    }
    if (!threw_dim_u) {
        std::cerr << "[FAIL] Test 5: expected invalid_argument for dimension mismatch\n";
        failed++;
    }

    // 6. Backward substitution: zero diagonal pivot throws
    std::cout << "Starting test 6...\n";
    Eigen::MatrixXd U_singular(3, 3);
    U_singular << 2, 3, 1,
                  0, 0, 2,
                  0, 0, 5;
    bool threw_singular_u = false;
    try {
        linalg::backwardSubstitution(U_singular, b_u);
    } catch (const std::runtime_error&) {
        threw_singular_u = true;
    }
    if (!threw_singular_u) {
        std::cerr << "[FAIL] Test 6: expected runtime_error for zero diagonal pivot\n";
        failed++;
    }

    if (failed > 0) {
        std::cerr << failed << " test(s) failed.\n";
        return 1;
    }

    std::cout << "All tests passed!\n";
    return 0;
}