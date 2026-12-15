/* Phase 11 greedy policy with a sequential whole-run ABI and compact costs.
 * Resident lists avoid scanning workloads assigned to unrelated hosts. */
#include <limits.h>
#include <stddef.h>

int schedule(int weighted, int n, int m, int penalty, const int *graph,
             const int *demand, const int *eligible, const int *tx,
             const int *rx, const int *initial, int *assignment,
             int *balance, int *history) {
    int heads[m], next[n];
    for (int h = 0; h < m; ++h) {
        heads[h] = -1;
        balance[2*h] = initial[2*h];
        balance[2*h+1] = initial[2*h+1];
    }
    for (int i = 0; i < n; ++i) assignment[i] = -1;
    int pointer = 0, dead = 0;
    for (int i = 0; i < n + (history != NULL); ++i) {
        if (pointer < n && !dead) {
            int best = -1, minimum = INT_MAX;
            for (int h = 0; h < m; ++h) {
                if (balance[2*h] < demand[2*i] ||
                    balance[2*h+1] < demand[2*i+1] ||
                    (weighted && !eligible[i*m+h])) continue;
                int score = weighted && heads[h] < 0 ? penalty : 0;
                int j = heads[h];
                for (; j >= 0; j = next[j]) {
                    if (graph[i*n+j]) break;
                    if (weighted) {
                        score += (tx[i*m+h] + rx[j*m+h]) & 7;
                        score += (tx[j*m+h] + rx[i*m+h]) & 7;
                    }
                }
                if (j >= 0) continue;
                if (score < minimum) {
                    minimum = score;
                    best = h;
                }
                if (!weighted) break;
            }
            if (best < 0) {
                dead = 1;
                if (!history) break;
            } else {
                assignment[i] = best;
                balance[2*best] -= demand[2*i];
                balance[2*best+1] -= demand[2*i+1];
                next[i] = heads[best];
                heads[best] = i;
                ++pointer;
            }
        }
        if (history) {
            *history++ = pointer;
            *history++ = dead;
            for (int j = 0; j < n; ++j) *history++ = assignment[j];
            for (int j = 0; j < 2*m; ++j) *history++ = balance[j];
        }
    }
    return pointer * 2 + dead;
}
