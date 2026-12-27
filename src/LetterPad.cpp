#include "LetterPad.h"
#include "LetterCanvas.h"
#include "Model.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <windowsx.h>
#include <dwmapi.h>

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{
    constexpr wchar_t windowClass[] = L"EMNISTLetterPad";
    constexpr int cells = DataManip::side;
    constexpr int paperSide = cells * 12;
    constexpr int margin = 10;
    constexpr int paperTop = 42;
    constexpr int width = paperSide + 2 * margin;
    constexpr int height = paperTop + paperSide + margin;
    constexpr COLORREF background = RGB(0, 0, 0);
    constexpr COLORREF ink = RGB(255, 255, 255);
    constexpr COLORREF grid = RGB(46, 46, 46);

    enum Action { submit, clear, space, period, undo };

    Model loadLetters(const std::filesystem::path& path)
    {
        auto model = Model::load(path);
        if (model.classifier.outputSize() != 26 || model.labelOffset != 1)
            throw std::invalid_argument("Choose an EMNIST Letters model with 26 classes and labels 1 through 26.");
        return model;
    }

    void fill(HDC dc, const RECT& area, COLORREF color)
    {
        SetDCBrushColor(dc, color);
        FillRect(dc, &area, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
    }

    void text(HDC dc, RECT area, const wchar_t* label)
    {
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, ink);
        DrawTextW(dc, label, -1, &area, DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | DT_END_ELLIPSIS);
    }

    class LetterPad
    {
    public:
        LetterPad(const std::vector<std::filesystem::path>& files, const std::filesystem::path& initial)
            : files_(files), model_(loadLetters(initial))
        {
            const auto selected = std::ranges::find_if(files, [&](const auto& file)
            {
                return std::filesystem::equivalent(file, initial);
            });
            if (selected == files.end())
                throw std::runtime_error("The selected model is missing from the models folder.");
            selected_ = static_cast<int>(selected - files.begin());
        }

        void run()
        {
            SetProcessDPIAware();
            const auto screen = GetDC(nullptr);
            dpi_ = GetDeviceCaps(screen, LOGPIXELSX);
            ReleaseDC(nullptr, screen);
            // Keep the controls reachable on small laptop displays with scaling enabled.
            RECT workArea{};
            if (SystemParametersInfoW(SPI_GETWORKAREA, 0, &workArea, 0))
            {
                const int available = workArea.bottom - workArea.top - GetSystemMetrics(SM_CYCAPTION)
                                      - 2 * GetSystemMetrics(SM_CYFIXEDFRAME);
                dpi_ = std::min(dpi_, available * 96 / height);
            }

            WNDCLASSW type{};
            type.lpfnWndProc = windowProcedure;
            type.hInstance = GetModuleHandleW(nullptr);
            type.hCursor = LoadCursor(nullptr, IDC_ARROW);
            type.lpszClassName = windowClass;
            if (!RegisterClassW(&type))
                throw std::runtime_error("Could not register the letter pad window.");

            constexpr DWORD style = WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_CLIPCHILDREN;
            RECT bounds = rect(0, 0, width, height);
            AdjustWindowRect(&bounds, style, FALSE);
            const auto window = CreateWindowW(windowClass, L"EMNIST Letter Pad", style,
                                               CW_USEDEFAULT, CW_USEDEFAULT, bounds.right - bounds.left,
                                               bounds.bottom - bounds.top, nullptr, nullptr, type.hInstance, this);
            if (!window)
                throw std::runtime_error("Could not open the letter pad window.");

            const BOOL dark = TRUE;
            DwmSetWindowAttribute(window, DWMWA_USE_IMMERSIVE_DARK_MODE, &dark, sizeof(dark));
            DWORD mode;
            console_ = GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), &mode) != 0;
            if (console_)
            {
                std::cout << "Draw one letter at a time. Press Enter to add it.\n"
                             "Space  Add a space    .  Add a period\n"
                             "Backspace  Undo last character    Esc  Clear drawing\n\n"
                             "Sentence: " << std::flush;
            }
            ShowWindow(window, SW_SHOWNORMAL);
            SetFocus(window);
            MSG message{};
            while (GetMessageW(&message, nullptr, 0, 0) > 0)
            {
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
            if (!console_)
                std::cout << sentence_;
            std::cout << std::endl;
        }

    private:
        int px(int value) const { return MulDiv(value, dpi_, 96); }
        RECT rect(int x, int y, int w, int h) const
        {
            return {px(x), px(y), px(x + w), px(y + h)};
        }

        void createControls()
        {
            font_ = CreateFontW(-px(16), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                                OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                                FIXED_PITCH, L"Consolas");
            paper_ = rect(margin, paperTop, paperSide, paperSide);
            constexpr DWORD style = WS_VISIBLE | WS_CHILD | WS_VSCROLL | CBS_DROPDOWNLIST |
                                    CBS_OWNERDRAWFIXED | CBS_HASSTRINGS;
            picker_ = CreateWindowW(L"COMBOBOX", L"", style, px(66), px(7), px(width - margin - 66), px(200),
                                    window_, reinterpret_cast<HMENU>(1), GetModuleHandleW(nullptr), nullptr);
            if (!picker_)
                throw std::runtime_error("Could not create the model picker.");
            SendMessageW(picker_, WM_SETFONT, reinterpret_cast<WPARAM>(font_), TRUE);
            SendMessageW(picker_, CB_SETITEMHEIGHT, 0, px(22));
            SendMessageW(picker_, CB_SETITEMHEIGHT, -1, px(22));
            for (const auto& file : files_)
            {
                const auto name = file.stem().wstring();
                SendMessageW(picker_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(name.c_str()));
            }
            SendMessageW(picker_, CB_SETCURSEL, selected_, 0);
        }

        void drawModel(const DRAWITEMSTRUCT& item) const
        {
            const bool highlighted = (item.itemState & ODS_SELECTED) && !(item.itemState & ODS_COMBOBOXEDIT);
            fill(item.hDC, item.rcItem, highlighted ? grid : background);
            if (item.itemID >= files_.size())
                return;
            const auto original = SelectObject(item.hDC, font_);
            auto area = item.rcItem;
            area.left += px(5);
            text(item.hDC, area, files_[item.itemID].stem().c_str());
            SelectObject(item.hDC, original);
        }

        void paint()
        {
            PAINTSTRUCT paint{};
            const auto dc = BeginPaint(window_, &paint);
            const auto original = SelectObject(dc, font_);
            fill(dc, paint.rcPaint, background);
            text(dc, rect(margin, 7, 56, 28), L"Model");

            // The guides exist only in the window, outside the ink buffer used for inference.
            const int size = paper_.right - paper_.left;
            for (int i = 0; i <= cells; ++i)
            {
                const int offset = MulDiv(i, size, cells);
                const int x = paper_.left + offset;
                const int y = paper_.top + offset;
                fill(dc, {x, paper_.top, x + 1, paper_.bottom + 1}, grid);
                fill(dc, {paper_.left, y, paper_.right + 1, y + 1}, grid);
            }

            // SRCPAINT leaves the grid visible through black pixels and covers it with white ink.
            struct InkBitmap
            {
                BITMAPINFOHEADER header{};
                RGBQUAD palette[2]{{0, 0, 0, 0}, {255, 255, 255, 0}};
            } bitmap;
            bitmap.header.biSize = sizeof(BITMAPINFOHEADER);
            bitmap.header.biWidth = LetterCanvas::side;
            bitmap.header.biHeight = -LetterCanvas::side;
            bitmap.header.biPlanes = 1;
            bitmap.header.biBitCount = 8;
            bitmap.header.biClrUsed = 2;
            StretchDIBits(dc, paper_.left, paper_.top, paper_.right - paper_.left, paper_.bottom - paper_.top,
                          0, 0, LetterCanvas::side, LetterCanvas::side, canvas_.ink().data(),
                          reinterpret_cast<const BITMAPINFO*>(&bitmap), DIB_RGB_COLORS, SRCPAINT);
            SelectObject(dc, original);
            EndPaint(window_, &paint);
        }

        POINT canvasPoint(LPARAM position) const
        {
            const int size = paper_.right - paper_.left;
            return {std::clamp((GET_X_LPARAM(position) - paper_.left) * LetterCanvas::side / size,
                               0L, long(LetterCanvas::side - 1)),
                    std::clamp((GET_Y_LPARAM(position) - paper_.top) * LetterCanvas::side / size,
                               0L, long(LetterCanvas::side - 1))};
        }

        void drawTo(POINT point)
        {
            canvas_.stroke(last_.x, last_.y, point.x, point.y);
            last_ = point;
            InvalidateRect(window_, &paper_, FALSE);
        }

        void clearCanvas()
        {
            if (drawing_)
                ReleaseCapture();
            canvas_.clear();
            InvalidateRect(window_, &paper_, FALSE);
        }

        void append(char character)
        {
            sentence_ += character;
            if (console_)
                std::cout << character << std::flush;
        }

        void act(Action action)
        {
            switch (action)
            {
            case submit:
                if (canvas_.empty())
                    return;
                {
                    const auto scores = model_.predict(canvas_.image());
                    const auto best = std::ranges::max_element(scores);
                    append(static_cast<char>('A' + (best - scores.begin())));
                }
                clearCanvas();
                break;
            case clear:
                clearCanvas();
                return;
            case space:
                if (!sentence_.empty() && sentence_.back() != ' ')
                    append(' ');
                break;
            case period:
                if (!sentence_.empty() && sentence_.back() != ' ' && sentence_.back() != '.')
                    append('.');
                break;
            case undo:
                if (!sentence_.empty())
                {
                    sentence_.pop_back();
                    if (console_)
                        std::cout << "\b \b" << std::flush;
                }
                break;
            }
        }

        void changeModel()
        {
            const int choice = static_cast<int>(SendMessageW(picker_, CB_GETCURSEL, 0, 0));
            if (choice == CB_ERR || choice == selected_)
                return;
            try
            {
                model_ = loadLetters(files_.at(choice));
                selected_ = choice;
            }
            catch (const std::exception& error)
            {
                SendMessageW(picker_, CB_SETCURSEL, selected_, 0);
                MessageBoxA(window_, error.what(), "Could not load model", MB_ICONERROR);
            }
        }

        LRESULT handle(UINT message, WPARAM wParam, LPARAM lParam)
        {
            switch (message)
            {
            case WM_CREATE:
                createControls();
                return 0;
            case WM_PAINT:
                paint();
                return 0;
            case WM_DRAWITEM:
                drawModel(*reinterpret_cast<const DRAWITEMSTRUCT*>(lParam));
                return TRUE;
            case WM_CTLCOLORLISTBOX:
                return reinterpret_cast<LRESULT>(GetStockObject(BLACK_BRUSH));
            case WM_COMMAND:
                if (HIWORD(wParam) == CBN_SELCHANGE)
                    changeModel();
                if (HIWORD(wParam) == CBN_CLOSEUP)
                    SetFocus(window_);
                return 0;
            case WM_KEYDOWN:
                if (lParam & (1 << 30))
                    return 0;
                switch (wParam)
                {
                case VK_RETURN: act(submit); return 0;
                case VK_ESCAPE: act(clear); return 0;
                case VK_SPACE: act(space); return 0;
                case VK_BACK: act(undo); return 0;
                case VK_OEM_PERIOD:
                case VK_DECIMAL: act(period); return 0;
                }
                break;
            case WM_SETCURSOR:
                if (LOWORD(lParam) == HTCLIENT)
                {
                    POINT cursor{};
                    GetCursorPos(&cursor);
                    ScreenToClient(window_, &cursor);
                    if (PtInRect(&paper_, cursor))
                    {
                        SetCursor(LoadCursor(nullptr, IDC_CROSS));
                        return TRUE;
                    }
                }
                break;
            case WM_LBUTTONDOWN:
                SetFocus(window_);
                if (PtInRect(&paper_, {GET_X_LPARAM(lParam), GET_Y_LPARAM(lParam)}))
                {
                    drawing_ = true;
                    SetCapture(window_);
                    last_ = canvasPoint(lParam);
                    drawTo(last_);
                }
                return 0;
            case WM_MOUSEMOVE:
                if (drawing_)
                    drawTo(canvasPoint(lParam));
                return 0;
            case WM_LBUTTONUP:
                if (drawing_)
                {
                    drawTo(canvasPoint(lParam));
                    ReleaseCapture();
                }
                return 0;
            case WM_CAPTURECHANGED:
                drawing_ = false;
                return 0;
            case WM_DESTROY:
                DeleteObject(font_);
                PostQuitMessage(0);
                return 0;
            }
            return DefWindowProcW(window_, message, wParam, lParam);
        }

        static LRESULT CALLBACK windowProcedure(HWND window, UINT message, WPARAM wParam, LPARAM lParam)
        {
            if (message == WM_NCCREATE)
            {
                const auto create = reinterpret_cast<const CREATESTRUCTW*>(lParam);
                auto* pad = static_cast<LetterPad*>(create->lpCreateParams);
                pad->window_ = window;
                SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(pad));
            }
            auto* pad = reinterpret_cast<LetterPad*>(GetWindowLongPtrW(window, GWLP_USERDATA));
            if (!pad)
                return DefWindowProcW(window, message, wParam, lParam);
            try
            {
                return pad->handle(message, wParam, lParam);
            }
            catch (const std::exception& error)
            {
                MessageBoxA(window, error.what(), "Letter Pad", MB_ICONERROR);
                return message == WM_CREATE ? -1 : 0;
            }
        }

        const std::vector<std::filesystem::path>& files_;
        Model model_;
        LetterCanvas canvas_;
        std::string sentence_;
        HWND window_ = nullptr;
        HWND picker_ = nullptr;
        HFONT font_ = nullptr;
        RECT paper_{};
        POINT last_{};
        int dpi_ = 96;
        int selected_ = 0;
        bool drawing_ = false;
        bool console_ = false;
    };
}

void runLetterPad(const std::vector<std::filesystem::path>& models, const std::filesystem::path& initialModel)
{
    LetterPad(models, initialModel).run();
}
