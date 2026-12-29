"""Optional browser verification for the self-contained release, packaged site or local app."""

import argparse
from pathlib import Path
from urllib.parse import urlsplit


def verify(page, url, live, width, screenshot_dir, exercise=False):
    from playwright.sync_api import expect

    errors = []
    requests = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.on("request", lambda req: requests.append(req.url))
    page.set_default_timeout(10000)
    page.goto(url)
    find = page.locator

    def fits():
        assert page.evaluate("document.body.scrollWidth<=innerWidth"), f"Overflow at {width}px"

    def screenshot(name):
        if screenshot_dir:
            screenshot_dir.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=screenshot_dir / f"{name}-{width}.png")

    expect(find("#noteCount")).to_have_text("555")
    expect(find("#passages .citation")).to_have_count(3)
    expect(find("#passages")).to_contain_text("S3")
    screenshot("search")
    fits()
    find("#passages .citation").first.click()
    expect(find("#sources details[open]").first).to_be_visible()
    example_data = page.evaluate(
        "JSON.parse(document.getElementById('payload').textContent).examples"
    )
    assert len(example_data) == 6
    for i, example in enumerate(example_data):
        find("#examples").click()
        find("#exampleList button").nth(i).click()
        find("#showAnswer").click()
        expected = example["answer"]
        expect(find("#sources details")).to_have_count(5)
        assert find("#sources details").evaluate_all("els=>els.map(e=>e.id)") == [
            "source-" + k for k in expected["ranked"]
        ]
        if expected["visible"]:
            cite = find("#savedAnswer .answerCite").first
            expect(cite).to_be_visible()
            ref = int(cite.inner_text().strip("[]"))
            target = "source-" + expected["ranked"][ref - 1]
            assert cite.get_attribute("aria-controls") == target
            cite.click()
            expect(find("#" + target + "[open]")).to_be_visible()
        else:
            expect(find("#savedAnswer")).to_contain_text("Response withheld")
            expect(find("#savedAnswer .answerCite")).to_have_count(0)
        fits()
    find("#showExcerpts").click()
    find('[data-depth="10"]').click()
    expect(find("#sources details")).to_have_count(10)
    find("#question").fill("How do I check an AWS access key for rotation?")
    find("#submit").click()
    expect(find("#runMode")).to_have_text(
        "Live hybrid search" if live else "In-browser keyword search"
    )
    expect(find("#answerToggle")).to_be_hidden()
    expect(find("#passages .citation").first).to_be_visible()
    provider = page.evaluate("JSON.parse(document.getElementById('payload').textContent).live")
    if provider:
        expect(find("#generate")).to_be_visible()
    else:
        expect(find("#generate")).to_be_hidden()
    if exercise:
        if not live or not provider or provider["location"] != "local":
            raise ValueError("Live test requires an explicitly enabled local provider")
        find("#question").fill(
            "How does S3 Block Public Access affect public grants in a bucket policy?"
        )
        find('[data-depth="5"]').click()
        find("#submit").click()
        expect(find("#generate")).to_be_visible()
        with page.expect_response(lambda r: r.url == url + "api/answer", timeout=300000) as event:
            find("#generate").click()
        response = event.value
        assert response.status == 200, response.status
        actual = response.json()
        print(
            "Generation", actual["model"], actual["elapsed_ms"], "ms", actual["visible"], flush=True
        )
        if actual["visible"]:
            expect(find("#liveAnswer")).to_be_visible()
            cite = find("#liveAnswer .answerCite").first
            ref = int(cite.inner_text().strip("[]"))
            target = "source-" + actual["ranked"][ref - 1]
            assert cite.get_attribute("aria-controls") == target
            cite.click()
            expect(find("#" + target + "[open]")).to_be_visible()
            find("#showExcerpts").click()
            expect(find("#passages")).to_be_visible()
        else:
            expect(find("#generationStatus")).to_contain_text("Answer withheld")
            expect(find("#passages")).to_be_visible()
    assert requests.count(url + "api/answer") == int(exercise)
    if not live:
        find("#question").fill("Hello")
        find("#submit").click()
        expect(find("#result")).to_be_hidden()
        expect(find("#feedback")).to_be_visible()
    expect(find("#openResults")).to_contain_text("240")
    find("#openResults").click()
    expect(find("#v26Scores article")).to_have_count(2)
    expect(find("#v26Select option")).to_have_count(108)
    assert page.url == url + "#benchmark"
    screenshot("benchmark")
    groups = page.evaluate("JSON.parse(document.getElementById('payload').textContent).v26.groups")
    for tab, total in enumerate((108, 12)):
        find("#v26Picker button").nth(tab).click()
        records = groups[tab]["cases"]
        assert len(records) == total
        for cloud in ("aws", "azure", "gcp", "all"):
            find("#v26Cloud").select_option(cloud)
            sample = [t for t in records if cloud == "all" or t["cloud"] == cloud]
            expect(find("#v26Select option")).to_have_count(len(sample))
            for j in (0, 1):
                passed = sum(t["answers"][j]["passed"] for t in sample)
                expect(find("#v26Scores .tally strong").nth(j)).to_have_text(
                    f"{passed}/{len(sample)}"
                )
            for value in ("changed", "failed", "gained", "lost", "all"):
                find("#v26Filter").select_option(value)
                count = 0
                for t in sample:
                    left, right = [a["passed"] for a in t["answers"]]
                    count += {
                        "changed": left != right,
                        "failed": not (left and right),
                        "gained": right and not left,
                        "lost": left and not right,
                        "all": True,
                    }[value]
                expect(find("#v26Select option")).to_have_count(count)
                assert find("#v26Empty").is_visible() == (count == 0)
            fits()
        if find("#v26Changed").is_visible():
            find("#v26Changed").click()
            expect(find("#v26Filter")).to_have_value("changed")
            screenshot("changed-" + str(tab))
            find("#v26Filter").select_option("all")
        for i, t in enumerate(records):
            find("#v26Select").select_option(str(i))
            expect(find("#v26Question")).to_have_text(t["question"])
            expect(find("#v26Answers .review")).to_have_count(4)
            expect(find("#v26Notes p")).to_have_count(len(t["notes"]))
            for j, answer in enumerate(t["answers"]):
                article = find("#v26Answers article").nth(j)
                refs = article.locator(".answerCite").evaluate_all(
                    "els=>els.map(e=>[e.textContent,e.getAttribute('aria-controls')])"
                )
                for text, target in refs:
                    rank = int(text.strip("[]"))
                    assert 1 <= rank <= answer["depth"] and target == f"v26Note-{rank - 1}"
            fits()
        find("#v26Select").select_option("0")
        cite = find("#v26Answers .answerCite").first
        target = cite.get_attribute("aria-controls")
        cite.click()
        expect(find("#v26Evidence[open]")).to_be_visible()
        expect(find("#" + target)).to_be_focused()
        find("#v26Return").click()
        expect(cite).to_be_focused()
    find("#legacy25 > summary").click()
    expect(find("#studyScores article")).to_have_count(2)
    expect(find("#studyStability button")).to_have_count(2)
    find("#studyStability button").first.click()
    expect(find("#studyAnswers .prior")).to_contain_text("V2.4")
    expect(find("#studyAnswers .review.earlier")).to_have_count(2)
    for tab, total in ((0, 12), (1, 24)):
        find("#studyPicker button").nth(tab).click()
        expect(find("#studySelect option")).to_have_count(total)
        for n in range(total):
            find("#studySelect").select_option(str(n))
            expect(find("#studyAnswers article")).to_have_count(2)
            expect(find("#studyAnswers .review:not(.earlier)")).to_have_count(4)
            fits()
        citation = find("#studyAnswers .answerCite").first
        citation.click()
        expect(find("#studyEvidence[open]")).to_be_visible()
    find("#legacy24 > summary").click()
    expect(find("#experimentScores article")).to_have_count(3)
    for tab in (0, 1):
        find("#experimentPicker button").nth(tab).click()
        expect(find("#experimentSelect option")).to_have_count(12)
        for n in range(12):
            find("#experimentSelect").select_option(str(n))
            expect(find("#experimentAnswers article")).to_have_count(3)
            expect(find("#experimentAnswers .review:not(.earlier)")).to_have_count(6)
            fits()
        cite = find("#experimentAnswers .answerCite").first
        cite.click()
        expect(find("#ticketEvidence[open]")).to_be_visible()
    find("#experimentPicker button").first.click()
    expect(find("#stability button")).to_have_count(3)
    find("#stability button").first.click()
    expect(find("#experimentAnswers .prior")).to_have_count(1)
    find("#archive > summary").click()
    expect(find("#comparison")).to_contain_text("112/120")
    find("#browserMode").click()
    expect(find("#comparison")).to_contain_text("101/120")
    find("#groupPicker button").last.click()
    expect(find("#comparison")).to_contain_text("32/36")
    find("#hybridMode").click()
    expect(find("#comparison")).to_contain_text("35/36")
    find("#pilotSelect").select_option("11")
    expect(find("#caseAnswers article")).to_have_count(3)
    fits()
    find("#searchTab").click()
    expect(find("#searchView")).to_be_visible()
    assert page.url == url + "#search"
    assert not errors, errors
    assert all(
        req == url or (live and req in (url + "api/search", url + "api/answer")) for req in requests
    ), requests
    print("Passed", width, "px", "local hybrid" if live else "static")


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=Path, default=Path("reports/runs/v26/site/index.html"))
    parser.add_argument(
        "--port", type=int, help="Test the live app at 127.0.0.1 on this port instead"
    )
    parser.add_argument("--executable", type=Path, help="Optional local Chromium executable")
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument(
        "--exercise-local-model",
        action="store_true",
        help="Submit a single live query to an enabled local model",
    )
    args = parser.parse_args()
    if args.exercise_local_model and not args.port:
        parser.error("--exercise-local-model requires --port")
    url = f"http://127.0.0.1:{args.port}/" if args.port else args.page.resolve().as_uri()
    with sync_playwright() as runner:
        browser = runner.chromium.launch(
            executable_path=str(args.executable) if args.executable else None,
            args=["--disable-gpu", "--disable-dev-shm-usage"],
        )
        try:
            for width in (1280, 390):
                page = browser.new_page(viewport={"width": width, "height": 890})
                page.route(
                    "**/*",
                    lambda route: (
                        route.continue_()
                        if urlsplit(route.request.url).netloc == urlsplit(url).netloc
                        else route.abort()
                    ),
                )
                verify(
                    page,
                    url,
                    bool(args.port),
                    width,
                    args.screenshots,
                    args.exercise_local_model and width == 1280,
                )
                page.close()
        finally:
            browser.close()


if __name__ == "__main__":
    main()
