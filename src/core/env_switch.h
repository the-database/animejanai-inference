/*
 * core/env_switch.h — reading an on/off environment variable (AJI_NATIVE,
 * AJI_NO_GRAPH).
 */

#ifndef AJI_CORE_ENV_SWITCH_H
#define AJI_CORE_ENV_SWITCH_H

#include <cctype>
#include <cstddef>
#include <cstring>
#include <initializer_list>

namespace ajicore {

enum class EnvSwitch { Unset, Off, On };

// A variable's value (getenv's result): null, empty or only whitespace is Unset; 0, off, no or
// false, in any case and with surrounding whitespace (cmd's `set X=0 && ...` keeps the space), is
// Off; anything else is On.
inline EnvSwitch env_switch(const char *v)
{
    if (!v)
        return EnvSwitch::Unset;
    while (std::isspace((unsigned char)*v))
        ++v;
    size_t n = std::strlen(v);
    while (n && std::isspace((unsigned char)v[n - 1]))
        --n;
    if (!n)
        return EnvSwitch::Unset;
    for (const char *off : {"0", "off", "no", "false"}) {
        size_t i = 0;
        while (i < n && off[i] && std::tolower((unsigned char)v[i]) == off[i])
            ++i;
        if (i == n && !off[i])
            return EnvSwitch::Off;
    }
    return EnvSwitch::On;
}

} // namespace ajicore

#endif
