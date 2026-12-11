#include <cstdlib>
#include <iostream>
#include <string>

int main() {
  const std::string cxx =
      "clang++ -std=c++20 -O3 -march=native -Wall -Wextra -I.";

  std::string cmd1 = cxx + " main.cpp -o /tmp/tinygrad_g1 && /tmp/tinygrad_g1";
  int rc1 = std::system(cmd1.c_str());
  std::system("rm -f /tmp/tinygrad_g1");
  if (rc1 != 0) {
    std::cerr << "[err] gate 1 failed (exit=" << rc1 << ")\n";
    return 1;
  }

  std::string cmd2 =
      cxx + " honeybee.cpp -o /tmp/tinygrad_g2 && /tmp/tinygrad_g2";
  int rc2 = std::system(cmd2.c_str());
  std::system("rm -f /tmp/tinygrad_g2");
  if (rc2 != 0) {
    std::cerr << "[err] gate 2 failed (exit=" << rc2 << ")\n";
    return 1;
  }

  std::cout << "\n[ok] gate 1 + gate 2 completed\n";
  return 0;
}