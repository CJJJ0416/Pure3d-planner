extern "C" __global__
void query(const double* xyz, const long long* order,
           const int* first, const int* last, int count,
           int ox, int oy, int oz, int nx, int ny, int nz, double width,
           double* distance) {
    const int point = blockDim.x * blockIdx.x + threadIdx.x;
    if (point >= count) return;
    const double x = xyz[3 * point], y = xyz[3 * point + 1], z = xyz[3 * point + 2];
    const int cx = (int) floor(x / width) - ox;
    const int cy = (int) floor(y / width) - oy;
    const int cz = (int) floor(z / width) - oz;

    const double infinity = __longlong_as_double(0x7ff0000000000000LL);
    double best[KNN_COUNT];
    #pragma unroll
    for (int i = 0; i < KNN_COUNT; ++i) {
        best[i] = infinity;
    }
    const int max_ring = max(max(max(cx, nx - 1 - cx), max(cy, ny - 1 - cy)),
                             max(cz, nz - 1 - cz));
    for (int ring = 0; ring <= max_ring; ++ring) {
        const int xmin = max(0, cx - ring), xmax = min(nx - 1, cx + ring);
        const int ymin = max(0, cy - ring), ymax = min(ny - 1, cy + ring);
        const int zmin = max(0, cz - ring), zmax = min(nz - 1, cz + ring);
        for (int i = xmin; i <= xmax; ++i) {
            for (int j = ymin; j <= ymax; ++j) {
                for (int k = zmin; k <= zmax; ++k) {
                    if (max(max(abs(i - cx), abs(j - cy)), abs(k - cz)) != ring) continue;
                    const int id = (i * ny + j) * nz + k;
                    for (int pos = first[id]; pos < last[id]; ++pos) {
                        const long long other = order[pos];
                        if (point == other) continue;
                        const double dx = xyz[3 * other] - x;
                        const double dy = xyz[3 * other + 1] - y;
                        const double dz = xyz[3 * other + 2] - z;
                        const double sq = dx * dx + dy * dy + dz * dz;
                        if (sq >= best[KNN_COUNT - 1]) continue;
                        double value = sq;
                        #pragma unroll
                        for (int n = 0; n < KNN_COUNT; ++n) {
                            if (value < best[n]) {
                                const double previous = best[n];
                                best[n] = value;
                                value = previous;
                            }
                        }
                    }
                }
            }
        }
        // Every unvisited cell lies beyond at least one of these faces.
        double bound = infinity;
        if (xmin > 0) bound = fmin(bound, x - (ox + xmin) * width);
        if (xmax < nx - 1) bound = fmin(bound, (ox + xmax + 1) * width - x);
        if (ymin > 0) bound = fmin(bound, y - (oy + ymin) * width);
        if (ymax < ny - 1) bound = fmin(bound, (oy + ymax + 1) * width - y);
        if (zmin > 0) bound = fmin(bound, z - (oz + zmin) * width);
        if (zmax < nz - 1) bound = fmin(bound, (oz + zmax + 1) * width - z);
        if (best[KNN_COUNT - 1] <= bound * bound) break;
    }
    #pragma unroll
    for (int i = 0; i < KNN_COUNT; ++i) {
        distance[KNN_COUNT * point + i] = sqrt(best[i]);
    }
}

extern "C" __global__
void ranges(const int* keys, const long long* order, int count, int* first, int* last) {
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= count) return;
    const int key = keys[order[i]];
    if (i == 0 || key != keys[order[i - 1]]) first[key] = i;
    if (i + 1 == count || key != keys[order[i + 1]]) last[key] = i + 1;
}
