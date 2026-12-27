#pragma once

#include "DataManip.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

// Keep the ink at drawing resolution until a letter is submitted.
class LetterCanvas
{
public:
    static constexpr int side = 16 * DataManip::side;
    using Image = std::array<float, DataManip::pixelsPerImage>;

    void stroke(int x0, int y0, int x1, int y1);
    void clear();
    [[nodiscard]] bool empty() const noexcept { return left_ > right_; }
    [[nodiscard]] std::span<const std::uint8_t> ink() const noexcept { return pixels_; }
    [[nodiscard]] Image image() const;

private:
    std::vector<std::uint8_t> pixels_ = std::vector<std::uint8_t>(side * side);
    int left_ = side;
    int top_ = side;
    int right_ = -1;
    int bottom_ = -1;
};
