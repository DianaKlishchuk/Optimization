#include <iostream>
#include <cmath>
#include <iomanip>
#include <vector>
using namespace std;

int Nf = 0;

double f(double x) {
    Nf++;
    return (2.0 - x * x) * sin(x + 0.5) - (2.0 * cos(x + 0.5) + 1.0) * x;
}

int main() {
    setlocale(LC_ALL, "");

    double x0 = 1.45;
    double delta = 0.1;
    double f0 = f(x0);
    double x_left = x0 - delta;
    double x_right = x0 + delta;
    double f_left = f(x_left);
    double f_right = f(x_right);

    cout << fixed << setprecision(6);
    cout << "Method Sven\n";
    cout << "x0 = " << x0 << ", delta = " << delta << "\n\n";

    cout << left
        << setw(6) << "k"
        << setw(12) << "delta"
        << setw(12) << "x_k"
        << setw(14) << "f(x_k)"
        << setw(18) << "Comparison"
        << "\n";
    cout << string(62, '-') << "\n";
    cout << setw(6) << 0
        << setw(12) << delta
        << setw(12) << x0
        << setw(14) << f0
        << setw(18) << "-"
        << "\n";
    cout << setw(6) << 1
        << setw(12) << delta
        << setw(12) << x_left
        << setw(14) << f_left
        << setw(18) << (f_left < f0 ? "Left < f0" : "Left > f0")
        << "\n";
    cout << setw(6) << 2
        << setw(12) << delta
        << setw(12) << x_right
        << setw(14) << f_right
        << setw(18) << (f_right < f0 ? "Right < f0" : "Right > f0")
        << "\n";

    double a0, b0;

    if (f_left >= f0 && f_right >= f0) {
        a0 = x_left;
        b0 = x_right;
    }
    else {
        int direction;

        if (f_left < f_right && f_left < f0)
            direction = -1;
        else
            direction = 1;

        double x_prev = x0;
        double f_prev = f0;
        double x_curr = (direction == 1) ? x_right : x_left;
        double f_curr = (direction == 1) ? f_right : f_left;
        int k = 1;

        while (true) {
            double step = pow(2.0, k) * delta;
            double x_next = x_curr + direction * step;
            double f_next = f(x_next);

            cout << setw(6) << k + 2
                << setw(12) << step
                << setw(12) << x_next
                << setw(14) << f_next
                << setw(18) << (f_next < f_curr ? "Decreasing" : "Increasing")
                << "\n";

            if (f_next >= f_curr) {
                if (direction == 1) {
                    a0 = x_prev;
                    b0 = x_next;
                }
                else {
                    a0 = x_next;
                    b0 = x_prev;
                }
                break;
            }
            x_prev = x_curr;
            f_prev = f_curr;
            x_curr = x_next;
            f_curr = f_next;
            k++;
        }
    }

    cout << "\nInterval:\n";
    cout << "[a0, b0] = [" << a0 << "; " << b0 << "]\n";
    cout << "L0 = " << b0 - a0 << "\n";
    cout << "Nf = " << Nf << "\n";
}
