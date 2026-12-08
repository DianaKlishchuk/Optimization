#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
using namespace std;

int Nf = 0;

double f(double x)
{
    Nf++;
    return (2.0 - x * x) * sin(x + 0.5) - (2.0 * cos(x + 0.5) + 1.0) * x;
}

int main()
{
    cout << fixed << setprecision(6);
    double a = 1.45;
    double b = 1.75;
    double eps = 0.01;
    double delta = eps / 10.0;
    double a0 = a;
    double b0 = b;
    double L0 = b0 - a0;
    double R = L0 / eps;

    cout << "METHOD OF FIBONACCI" << endl;
    cout << "f(x) = (2 - x^2)sin(x + 0.5) - "
        << "(2cos(x + 0.5) + 1)x" << endl;
    cout << "\na0 = " << a0 << endl;
    cout << "b0 = " << b0 << endl;
    cout << "epsilon = " << eps << endl;
    cout << "delta = " << delta << endl;
    cout << "L0 = " << L0 << endl;
    cout << "R = L0 / epsilon = " << R << endl;

    vector<long long> F;

    F.push_back(0);
    F.push_back(1);
    F.push_back(1);

    int N = 2;

    cout << "\nTable of Fibonacci numbers:" << endl;
    cout << "N\tF[N]\tF[N] >= R" << endl;

    while (F[N] < R)
    {
        F.push_back(F[N] + F[N - 1]);
        N++;

        cout << N << "\t"
            << F[N] << "\t";

        if (F[N] >= R)
            cout << "YES";
        else
            cout << "NO";

        cout << endl;
    }

    cout << "\nN = " << N << endl;
    cout << "F[N] = " << F[N] << endl;

    cout << "\nFibonacci method table:" << endl;

    cout << setw(4) << "k"
        << setw(6) << "m"
        << setw(12) << "a_k"
        << setw(12) << "b_k"
        << setw(12) << "x1"
        << setw(12) << "x2"
        << setw(12) << "f(x1)"
        << setw(12) << "f(x2)"
        << setw(12) << "Lk"
        << setw(14) << "decision"
        << endl;

    int m = N;

    double x1 = a + (double)F[m - 2] / F[m] * (b - a);
    double x2 = a + (double)F[m - 1] / F[m] * (b - a);

    double f1 = f(x1);
    double f2 = f(x2);

    int k = 0;

    while (m >= 3)
    {
        m = N - k;

        if (m == 3)
        {
            double mid = (a + b) / 2.0;

            x1 = mid - delta / 2.0;
            x2 = mid + delta / 2.0;

            f1 = f(x1);
            f2 = f(x2);
        }

        cout << setw(4) << k
            << setw(6) << m
            << setw(12) << a
            << setw(12) << b
            << setw(12) << x1
            << setw(12) << x2
            << setw(12) << f1
            << setw(12) << f2
            << setw(12) << b - a;

        if (f1 <= f2)
        {
            cout << setw(14) << "b = x2" << endl;

            b = x2;

            if (m > 3)
            {
                x2 = x1;
                f2 = f1;

                x1 = a + (double)F[m - 3] / F[m - 1] * (b - a);
                f1 = f(x1);
            }
        }
        else
        {
            cout << setw(14) << "a = x1" << endl;

            a = x1;

            if (m > 3)
            {
                x1 = x2;
                f1 = f2;

                x2 = a + (double)F[m - 2] / F[m - 1] * (b - a);
                f2 = f(x2);
            }
        }

        k++;

        if (m == 3)
            break;
    }

    double xStar = (a + b) / 2.0;
    double fStar = f(xStar);
    double Lfinal = b - a;

    cout << "\nResult:" << endl;
    cout << "x* = " << xStar << endl;
    cout << "f(x*) = " << fStar << endl;
    cout << "Final interval: [" << a << "; " << b << "]" << endl;
    cout << "L_final = " << Lfinal << endl;
    cout << "\nNumber of iterations = " << k << endl;
    cout << "Number of function calculations Nf = " << Nf << endl;
    double guarantee = L0 / F[N];
    cout << "\nGuarantee check:" << endl;
    cout << "L0 / F[N] = " << guarantee << endl;
    cout << "L0 / F[N] + delta = " << guarantee + delta << endl;
    cout << "L_final = " << Lfinal << endl;

    if (Lfinal <= guarantee + delta)
    {
        cout << "Guarantee condition: YES" << endl;
    }
    else
    {
        cout << "Guarantee condition: NO" << endl;
    }

    double ag = a0;
    double bg = b0;
    double tau = (sqrt(5.0) - 1.0) / 2.0;
    double gx1 = ag + (1.0 - tau) * (bg - ag);
    double gx2 = ag + tau * (bg - ag);
    int goldenNf = 2;
    int goldenK = 0;
    double gf1 = f(gx1);
    double gf2 = f(gx2);

    while (bg - ag > eps)
    {
        if (gf1 <= gf2)
        {
            bg = gx2;
            gx2 = gx1;
            gf2 = gf1;
            gx1 = ag + (1.0 - tau) * (bg - ag);
            gf1 = f(gx1);
            goldenNf++;
        }
        else
        {
            ag = gx1;
            gx1 = gx2;
            gf1 = gf2;
            gx2 = ag + tau * (bg - ag);
            gf2 = f(gx2);
            goldenNf++;
        }

        goldenK++;
    }

    double goldenX = (ag + bg) / 2.0;
    double goldenF = f(goldenX);
    goldenNf++;

    cout << "\nCOMPARISON OF METHODS" << endl;

    cout << left
        << setw(24) << "Parameter"
        << setw(18) << "Fibonacci"
        << setw(18) << "Golden section"
        << endl;
    cout << string(60, '-') << endl;
    cout << setw(24) << "Iterations"
        << setw(18) << k
        << setw(18) << goldenK << endl;
    cout << setw(24) << "Nf"
        << setw(18) << Nf
        << setw(18) << goldenNf << endl;
    cout << setw(24) << "x*"
        << setw(18) << xStar
        << setw(18) << goldenX << endl;
    cout << setw(24) << "f(x*)"
        << setw(18) << fStar
        << setw(18) << goldenF << endl;
    cout << setw(24) << "Final interval"
        << setw(18) << Lfinal
        << setw(18) << bg - ag << endl;
}
