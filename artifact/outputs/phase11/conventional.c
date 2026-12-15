/* One fixed-order greedy transition. Packed buffers belong to the caller. */
#include <limits.h>

int advance(int policy, int n, int m, int i, int penalty,
            const int *graph, const int *demand, const int *eligible,
            const int *cost, int *assignment, int *balance) {
    int best = -1, minimum = INT_MAX;
    for (int h = 0; h < m; ++h) {
        if (policy && (balance[2*h] < demand[2*i] ||
                       balance[2*h+1] < demand[2*i+1])) continue;
        if (policy == 2 && !eligible[i*m+h]) continue;
        int legal = 1, score = 0, occupied = 0;
        for (int j = 0; j < n; ++j) {
            if (assignment[j] != h) continue;
            occupied = 1;
            if (graph[i*n+j]) { legal = 0; break; }
            if (policy == 2) {
                int out = cost[(h*n+i)*n+j], in = cost[(h*n+j)*n+i];
                if (out < 0 || in < 0) { legal = 0; break; }
                score += out + in;
            }
        }
        if (!legal) continue;
        if (policy == 2 && !occupied) score = penalty;
        if (score < minimum) { minimum = score; best = h; }
        if (policy != 2) break;
    }
    if (best >= 0) {
        assignment[i] = best;
        if (policy) {
            balance[2*best] -= demand[2*i];
            balance[2*best+1] -= demand[2*i+1];
        }
    }
    return best;
}
