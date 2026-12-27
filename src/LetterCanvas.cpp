#include "LetterCanvas.h"

#include <algorithm>

void LetterCanvas::clear()
{
    std::ranges::fill(pixels_, 0);
    left_ = top_ = side;
    right_ = bottom_ = -1;
}

void LetterCanvas::stroke(int x0, int y0, int x1, int y1)
{
    // A round brush swept along the entire segment also handles clicks and fast drags.
    constexpr int radius = side / 24;
    const int dx = x1 - x0;
    const int dy = y1 - y0;
    const int lengthSquared = dx * dx + dy * dy;
    const int xMin = std::max(0, std::min(x0, x1) - radius);
    const int xMax = std::min(side - 1, std::max(x0, x1) + radius);
    const int yMin = std::max(0, std::min(y0, y1) - radius);
    const int yMax = std::min(side - 1, std::max(y0, y1) + radius);
    for (int y = yMin; y <= yMax; ++y)
    {
        for (int x = xMin; x <= xMax; ++x)
        {
            const int projection = (x - x0) * dx + (y - y0) * dy;
            const float t = lengthSquared ? std::clamp(float(projection) / lengthSquared, 0.0f, 1.0f) : 0.0f;
            const float offsetX = x - x0 - t * dx;
            const float offsetY = y - y0 - t * dy;
            if (offsetX * offsetX + offsetY * offsetY <= radius * radius)
            {
                pixels_[y * side + x] = 1;
                left_ = std::min(left_, x);
                right_ = std::max(right_, x);
                top_ = std::min(top_, y);
                bottom_ = std::max(bottom_, y);
            }
        }
    }
}

LetterCanvas::Image LetterCanvas::image() const
{
    Image result{};
    if (empty())
        return result;

    // Fit the longest dimension into 22 pixels, leaving an EMNIST-style margin.
    // Canvas coordinates already have the upright orientation used by DataManip.
    constexpr int width = DataManip::side;
    constexpr int samples = 8;
    const int extent = std::max({right_ - left_ + 1, bottom_ - top_ + 1, side / 3});
    const float scale = extent / 22.0f;
    const float centerX = (left_ + right_ + 1) * 0.5f;
    const float centerY = (top_ + bottom_ + 1) * 0.5f;
    for (int row = 0; row < width; ++row)
    {
        for (int col = 0; col < width; ++col)
        {
            int coverage = 0;
            for (int sy = 0; sy < samples; ++sy)
            {
                const float y = centerY + (row + (sy + 0.5f) / samples - width / 2) * scale;
                if (y < 0 || y >= side)
                    continue;
                for (int sx = 0; sx < samples; ++sx)
                {
                    const float x = centerX + (col + (sx + 0.5f) / samples - width / 2) * scale;
                    if (x >= 0 && x < side)
                        coverage += pixels_[static_cast<int>(y) * side + static_cast<int>(x)];
                }
            }
            result[row * width + col] = float(coverage) / (samples * samples);
        }
    }
    return result;
}
