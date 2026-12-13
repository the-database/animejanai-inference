/*
 * core/fileio.cpp — see fileio.h.
 */

#include "fileio.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#include <libgen.h>
#include <sys/stat.h>
#endif

namespace fs = std::filesystem;

namespace ajicore {

#ifdef _WIN32
std::wstring widen_utf8(const std::string &s)
{
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 0)
        return std::wstring();
    std::wstring w((size_t)n - 1, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}

std::wstring win_long_path(const std::string &path)
{
    std::wstring w = widen_utf8(path);
    if (w.empty() || w.rfind(L"\\\\?\\", 0) == 0 ||
        w.rfind(L"\\\\.\\", 0) == 0)
        return w;

    DWORD need = GetFullPathNameW(w.c_str(), 0, nullptr, nullptr);
    if (need > 0) {
        std::vector<wchar_t> full(need);
        DWORD n = GetFullPathNameW(w.c_str(), need, full.data(), nullptr);
        if (n > 0 && n < need)
            w.assign(full.data(), n);
    }

    if (w.rfind(L"\\\\", 0) == 0)
        return L"\\\\?\\UNC" + w.substr(1);
    if (w.size() >= 2 && w[1] == L':')
        return L"\\\\?\\" + w;
    return w;
}

bool file_exists(const std::string &path)
{
    DWORD attrs = GetFileAttributesW(win_long_path(path).c_str());
    return attrs != INVALID_FILE_ATTRIBUTES &&
           !(attrs & FILE_ATTRIBUTE_DIRECTORY);
}

void remove_file(const std::string &path)
{
    DeleteFileW(win_long_path(path).c_str());
}

long long file_size(const std::string &path)
{
    WIN32_FILE_ATTRIBUTE_DATA a = {};
    if (!GetFileAttributesExW(win_long_path(path).c_str(), GetFileExInfoStandard,
                              &a))
        return -1;
    return ((long long)a.nFileSizeHigh << 32) | a.nFileSizeLow;
}

bool file_stamp(const std::string &path, long long *size, long long *mtime, long long *changed)
{
    HANDLE h = CreateFileW(win_long_path(path).c_str(), FILE_READ_ATTRIBUTES,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    FILE_BASIC_INFO info{};
    LARGE_INTEGER bytes{};
    const bool ok = GetFileInformationByHandleEx(h, FileBasicInfo, &info, sizeof(info)) &&
                    GetFileSizeEx(h, &bytes);
    CloseHandle(h);
    if (!ok) return false;
    *size = bytes.QuadPart;
    *mtime = info.LastWriteTime.QuadPart;
    *changed = info.ChangeTime.QuadPart;
    return true;
}

bool move_file(const std::string &from, const std::string &to)
{
    return MoveFileExW(win_long_path(from).c_str(), win_long_path(to).c_str(),
                       MOVEFILE_REPLACE_EXISTING) != 0;
}

bool read_file_bytes(const std::string &path, std::vector<char> *out)
{
    HANDLE h = CreateFileW(win_long_path(path).c_str(), GENERIC_READ,
                           FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE)
        return false;
    LARGE_INTEGER size = {};
    if (!GetFileSizeEx(h, &size) || size.QuadPart < 0 ||
        size.QuadPart > SIZE_MAX) {
        CloseHandle(h);
        return false;
    }
    out->resize((size_t)size.QuadPart);
    char *dst = out->data();
    size_t left = out->size();
    while (left > 0) {
        DWORD chunk = (DWORD)std::min<size_t>(left, 1u << 30);
        DWORD got = 0;
        if (!ReadFile(h, dst, chunk, &got, nullptr) || got == 0) {
            CloseHandle(h);
            return false;
        }
        dst += got;
        left -= got;
    }
    CloseHandle(h);
    return true;
}

void append_file_text(const std::string &path, const std::string &text)
{
    HANDLE h = CreateFileW(win_long_path(path).c_str(), FILE_APPEND_DATA,
                           FILE_SHARE_READ, nullptr, OPEN_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE)
        return;
    DWORD written = 0;
    WriteFile(h, text.data(), (DWORD)text.size(), &written, nullptr);
    CloseHandle(h);
}

bool write_file_bytes(const std::string &path, const void *data, size_t size)
{
    HANDLE h = CreateFileW(win_long_path(path).c_str(), GENERIC_WRITE, 0,
                           nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE)
        return false;
    const char *src = (const char *)data;
    size_t left = size;
    bool ok = true;
    while (ok && left > 0) {
        DWORD chunk = (DWORD)std::min<size_t>(left, 1u << 30);
        DWORD put = 0;
        ok = WriteFile(h, src, chunk, &put, nullptr) && put == chunk;
        src += put;
        left -= put;
    }
    ok = CloseHandle(h) && ok;
    if (!ok)
        remove_file(path);
    return ok;
}

std::FILE *fopen_utf8(const std::string &path, const char *mode)
{
    return _wfopen(win_long_path(path).c_str(), widen_utf8(mode).c_str());
}

std::string narrow_utf8(const std::wstring &w)
{
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr,
                                0, nullptr, nullptr);
    std::string s(n > 0 ? (size_t)n : 0, '\0');
    if (n > 0)
        WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), s.data(), n,
                            nullptr, nullptr);
    return s;
}

std::string own_dir()
{
    // wide, then UTF-8: the ANSI calls return the path in the process code
    // page, which mangles it in a host without a UTF-8 manifest (mpv.net,
    // .NET apps) wherever it isn't representable there
    HMODULE self = NULL;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       (LPCWSTR)&own_dir, &self);
    std::wstring w(32768, L'\0');
    DWORD n = GetModuleFileNameW(self, w.data(), (DWORD)w.size());
    w.resize(n < w.size() ? n : 0);
    size_t slash = w.find_last_of(L'\\');
    if (slash != std::wstring::npos)
        w.resize(slash);
    return narrow_utf8(w);
}
#else
bool file_exists(const std::string &path)
{
    std::error_code ec;
    return fs::is_regular_file(path, ec);
}

void remove_file(const std::string &path)
{
    std::error_code ec;
    fs::remove(path, ec);
}

long long file_size(const std::string &path)
{
    std::error_code ec;
    auto n = fs::file_size(path, ec);
    return ec ? -1 : (long long)n;
}

bool file_stamp(const std::string &path, long long *size, long long *mtime, long long *changed)
{
    struct stat st;
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode))
        return false;
    *size = (long long)st.st_size;
#ifdef __APPLE__
    *mtime = (long long)st.st_mtimespec.tv_sec * 1000000000LL + st.st_mtimespec.tv_nsec;
    *changed = (long long)st.st_ctimespec.tv_sec * 1000000000LL + st.st_ctimespec.tv_nsec;
#else
    *mtime = (long long)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
    *changed = (long long)st.st_ctim.tv_sec * 1000000000LL + st.st_ctim.tv_nsec;
#endif
    return true;
}

bool move_file(const std::string &from, const std::string &to)
{
    std::error_code ec;
    fs::rename(from, to, ec);
    return !ec;
}

bool read_file_bytes(const std::string &path, std::vector<char> *out)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return false;
    out->assign(std::istreambuf_iterator<char>(f),
                std::istreambuf_iterator<char>());
    return true;
}

void append_file_text(const std::string &path, const std::string &text)
{
    if (FILE *f = fopen(path.c_str(), "a")) {
        fwrite(text.data(), 1, text.size(), f);
        fclose(f);
    }
}

bool write_file_bytes(const std::string &path, const void *data, size_t size)
{
    FILE *f = fopen(path.c_str(), "wb");
    if (!f)
        return false;
    bool ok = fwrite(data, 1, size, f) == size;
    ok = fclose(f) == 0 && ok;
    if (!ok)
        remove_file(path);
    return ok;
}

std::FILE *fopen_utf8(const std::string &path, const char *mode)
{
    return fopen(path.c_str(), mode);
}

std::string own_dir()
{
    Dl_info info = {};
    if (!dladdr((void *)&own_dir, &info) || !info.dli_fname)
        return ".";
    char buf[4096];
    snprintf(buf, sizeof(buf), "%s", info.dli_fname);
    return dirname(buf);
}
#endif

} // namespace ajicore
