/* A two-latitude example for the C primer. Compile with a C11 compiler. */
#include <math.h>
#include <stddef.h>
#include <stdio.h>

static double global_mean(const double *field, const double *weights,
                          size_t nlat, size_t nlon)
{
    double total = 0.0;
    for (size_t j = 0; j < nlat; ++j) {
        for (size_t i = 0; i < nlon; ++i) {
            total += weights[j] * field[j * nlon + i];
        }
    }
    return total / (2.0 * (double)nlon);
}

int main(void)
{
    const double weights[2] = {1.0, 1.0};
    const double grid[8] = {270, 274, 278, 282, 288, 292, 296, 300};
    const double mean = global_mean(grid, weights, 2, 4);
    printf("Global mean = %.6f K\n", mean);
    return fabs(mean - 285.0) < 1e-12 ? 0 : 1;
}
