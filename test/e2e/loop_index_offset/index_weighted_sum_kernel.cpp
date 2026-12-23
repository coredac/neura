#define N 64

// The loop index is used both as an address and as a value.
int kernel(int x[]) {
  int sum = 0;
  for (int i = 0; i < N; ++i) {
    sum += i * x[i];
  }
  return sum;
}
