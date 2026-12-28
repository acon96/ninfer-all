#pragma once

// Runtime diagnostics shared by the Engine and its execution units.

#include <cstdint>
#include <functional>
#include <string>

namespace ninfer {

enum class DiagnosticLevel : std::uint8_t {
    Debug,
    Info,
    Warning,
    Error,
};

// One runtime diagnostic from the Engine: the device route profile it installs, recovery from out
// of memory or a failed worker step, and context stores rebuilt after that recovery.
struct Diagnostic {
    DiagnosticLevel level = DiagnosticLevel::Info;
    std::string message;
};

struct DiagnosticObserver {
    // Receives every diagnostic, from the worker thread or the constructing one; the product
    // decides which levels to show. Without a callback, Info and above go to stderr. Callback
    // exceptions are ignored so a logging failure cannot disturb execution.
    std::function<void(const Diagnostic& diagnostic)> callback;
};

} // namespace ninfer
