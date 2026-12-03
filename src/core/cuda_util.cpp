#include "cuda_util.h"

#include <cctype>
#include <cstdlib>

namespace ajicore {

std::string gpu_memory_note()
{
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return "free GPU memory unknown";
    }
    return std::to_string(free_b >> 20) + " of " + std::to_string(total_b >> 20) +
           " MB of GPU memory free";
}

bool parse_shape_wh(const std::string &settings, const char *key, int *w, int *h)
{
    size_t p = settings.find(key);
    if (p == std::string::npos)
        return false;
    p = settings.find(':', p);
    if (p == std::string::npos)
        return false;
    long v[8];
    int n = 0;
    size_t i = p + 1;
    while (n < 8 && i < settings.size() &&
           isdigit((unsigned char)settings[i])) {
        v[n++] = strtol(settings.c_str() + i, nullptr, 10);
        while (i < settings.size() && isdigit((unsigned char)settings[i]))
            i++;
        if (i < settings.size() && settings[i] == 'x')
            i++;
    }
    if (n < 2)
        return false;
    *w = (int)v[n - 1];  // ...HxW
    *h = (int)v[n - 2];
    return true;
}

}  // namespace ajicore
