"""Capture the final Streamlit tool and build a captioned 1080p demo video."""

from __future__ import annotations

import argparse
import asyncio
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from playwright.async_api import async_playwright


ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ROOT / "tmp" / "week8_demo_captures"
DASHBOARD_SHOT = ROOT / "output" / "visual" / "week8_dashboard.png"
OUTPUT = ROOT / "output" / "video" / "week8_tool_demo.mp4"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
WIDTH, HEIGHT = 1920, 1080


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    return ImageFont.truetype(str(Path(r"C:\Windows\Fonts") / name), size)


async def capture(url: str) -> list[Path]:
    CAPTURES.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(executable_path=str(CHROME), headless=True)
        page = await browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1)
        await page.goto(url, wait_until="networkidle", timeout=120_000)
        await page.wait_for_timeout(5_000)

        paths = []
        top = CAPTURES / "quote.png"
        await page.evaluate("window.scrollTo(0, 0)")
        await page.screenshot(path=str(top))
        DASHBOARD_SHOT.parent.mkdir(parents=True, exist_ok=True)
        await page.screenshot(path=str(DASHBOARD_SHOT))
        paths.append(top)

        for tab_name, anchor, filename in [
            ("Out-of-sample evaluation", "Week 6 sealed chronological test", "evaluation.png"),
            ("Sensitivity & stress", "One-at-a-time sensitivity", "stress.png"),
            ("Data operations", "Latest-completed-market-date refresh", "data.png"),
        ]:
            await page.get_by_role("tab", name=tab_name).click()
            await page.get_by_text(anchor, exact=True).scroll_into_view_if_needed()
            await page.wait_for_timeout(2_500)
            target = CAPTURES / filename
            await page.screenshot(path=str(target))
            paths.append(target)
        await browser.close()
        return paths


def wrap(draw: ImageDraw.ImageDraw, text: str, font_value, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=font_value)[2] <= width:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def title_frame(title: str, subtitle: str) -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), "#0B1F33")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 18), fill="#43A6DD")
    draw.text((120, 290), title, font=font(64, True), fill="white")
    draw.text((124, 390), subtitle, font=font(32), fill="#C9DEED")
    draw.line((124, 470, 920, 470), fill="#43A6DD", width=5)
    draw.text((124, 520), "JPM | K = $150 | T1 = 0.5y | T2 = 1.0y", font=font(28), fill="#86BDD9")
    draw.text((124, 920), "Research use only - not a tradable market quote", font=font(25), fill="#8EA6B8")
    return image


def caption_frame(source: Path, heading: str, caption: str) -> Image.Image:
    image = Image.open(source).convert("RGB").resize((WIDTH, HEIGHT))
    image = ImageEnhance.Brightness(image).enhance(0.94)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle((0, 0, WIDTH, 92), fill=(11, 31, 51, 238))
    draw.rectangle((0, HEIGHT - 160, WIDTH, HEIGHT), fill=(11, 31, 51, 242))
    draw.text((70, 22), heading, font=font(36, True), fill="white")
    caption_font = font(27)
    for index, line in enumerate(wrap(draw, caption, caption_font, WIDTH - 150)[:3]):
        draw.text((75, HEIGHT - 132 + index * 36), line, font=caption_font, fill="#E6F2F8")
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def build_frames(captures: list[Path]) -> list[tuple[Path, int]]:
    CAPTURES.mkdir(parents=True, exist_ok=True)
    scenes = [
        (title_frame("Week 8 Chooser Option Pricing Tool", "Dual pricing, empirical error margins, and model-risk diagnostics"), 40),
        (caption_frame(captures[0], "1. Dual pricing on one valuation row", "The final tool shows current-volatility BSM beside the selected Random-Forest volatility plus BSM route. Spot, rate, dividend yield, and features share one date."), 55),
        (caption_frame(captures[0], "2. Error margins and out-of-distribution guard", "Historical 90th-percentile absolute-error bands are descriptive, not confidence intervals. Inputs outside train-plus-validation support trigger an explicit warning and favor the BSM benchmark."), 50),
        (caption_frame(captures[1], "3. Sealed out-of-sample comparison", "On 253 chronological test dates, hybrid MAE is $2.23 versus $2.68 for BSM. Direct GBDT fails under a spot-price range shift and its predictions plateau."), 60),
        (caption_frame(captures[2], "4. Sensitivity and genuine historical stress", "The dashboard preserves all 24 one-at-a-time sensitivity results and 153 leakage-safe stress dates. RF plus BSM improves rate-spike MAE but underperforms during abrupt volatility spikes."), 60),
        (caption_frame(captures[3], "5. Data refresh and safe fallback", "The daily workflow checks the latest completed market date once, records every step, and retains the last usable row when an API or upstream publication is unavailable."), 55),
        (caption_frame(captures[1], "6. Correct interpretation", "The evaluation target is an optimal-boundary Monte Carlo numerical label, not an observed chooser-option trade. The application remains a reproducible research tool rather than a production quote service."), 45),
        (title_frame("Delivery complete", "Final dashboard + 10-15 page report + captioned tool demo"), 30),
    ]
    files: list[tuple[Path, int]] = []
    for index, (frame, duration) in enumerate(scenes, start=1):
        path = CAPTURES / f"scene-{index:02d}.png"
        frame.save(path, quality=95)
        files.append((path, duration))
    return files


def encode(frames: list[tuple[Path, int]]) -> Path:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    concat = CAPTURES / "concat.txt"
    lines = []
    for path, duration in frames:
        lines.extend([f"file '{path.as_posix()}'", f"duration {duration}"])
    lines.append(f"file '{frames[-1][0].as_posix()}'")
    concat.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat),
        "-vf", "fps=30", "-c:v", "libx264", "-preset", "medium", "-crf", "22",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(OUTPUT),
    ]
    subprocess.run(command, check=True)
    return OUTPUT


async def main(url: str) -> Path:
    captures = await capture(url)
    return encode(build_frames(captures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8501")
    args = parser.parse_args()
    print(asyncio.run(main(args.url)))
