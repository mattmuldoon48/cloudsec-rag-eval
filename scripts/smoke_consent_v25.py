"""Optional Playwright check for remote consent. All HTTP requests are intercepted offline."""

import argparse
import json
from pathlib import Path

ROOT = "http://127.0.0.1:11525/"


def verify(page, export):
    from playwright.sync_api import expect

    # Use the unsealed app export. Only its server settings change, in memory.
    prefix, marker, rest = export.read_text(encoding="utf-8").partition('id="payload">')
    raw, end, suffix = rest.partition("</script>")
    data = json.loads(raw)
    data["mode"] = "server"
    data["live"] = {
        "model": "OpenAI mock",
        "location": "remote",
        "disclosure": "OpenAI receives this question and the selected notes only after you confirm.",
    }
    html = prefix + marker + json.dumps(data).replace("<", "\\u003c") + end + suffix
    result = data["examples"][0]["results"]["10"]
    ranked = result["ranked"][::-1]  # Citations must follow the answer's order.
    searches, answers, errors = [], [], []
    page.on("pageerror", lambda err: errors.append(str(err)))

    def respond(route):
        req = route.request
        if req.url == ROOT:
            route.fulfill(body=html, content_type="text/html")
        elif req.url == ROOT + "api/search":
            searches.append(req)
            route.fulfill(json={**result, "question": req.post_data_json["question"]})
        elif req.url == ROOT + "api/answer":
            answers.append(req)
            if len(answers) > 1:
                route.fulfill(status=503, json={"error": "mock provider detail"})
                return
            route.fulfill(
                json={
                    "question": req.post_data_json["question"],
                    "ranked": ranked,
                    "text": "Check this note [2].",
                    "visible": True,
                    "model": data["live"]["model"],
                    "elapsed_ms": 10,
                }
            )
        else:
            errors.append(req.url)
            route.abort()

    page.route("**/*", respond)
    page.goto(ROOT)
    find = page.locator
    question = "How can I check public access to an S3 bucket?"
    find("#question").fill(question)
    find('[data-depth="10"]').click()
    find("#submit").click()
    expect(find("#liveDisclosure")).to_contain_text("OpenAI")
    payload = {"question": question, "depth": "10"}
    assert [req.post_data_json for req in searches] == [payload]
    assert not searches[0].header_value("x-cloudsec-consent")
    assert not answers
    find("#generate").click()
    expect(find("#confirmSend")).to_be_visible()
    assert not answers
    find("#cancelSend").click()
    expect(find("#generate")).to_be_visible()
    assert not answers

    find("#generate").click()
    find("#confirmSend").click()
    citation = find("#liveAnswer .answerCite")
    expect(citation).to_have_attribute("aria-controls", "source-" + ranked[1])
    citation.click()
    expect(find("#source-" + ranked[1] + "[open]")).to_be_visible()
    find("#showExcerpts").click()
    expect(find("#passages")).to_be_visible()
    assert len(answers) == 1
    req = answers[0]
    assert req.method == "POST" and req.post_data_json == payload
    assert req.header_value("x-cloudsec-consent") == "send"

    # A new search needs fresh consent. A failed request must preserve the excerpts.
    find("#question").fill("Which S3 bucket grants allow public access?")
    find("#submit").click()
    find("#generate").click()
    expect(find("#confirmSend")).to_be_visible()
    assert len(answers) == 1
    find("#confirmSend").click()
    expect(find("#generationStatus")).to_contain_text("Generation failed")
    expect(find("body")).not_to_contain_text("mock provider detail")
    expect(find("#liveAnswer")).to_be_hidden()
    expect(find("#passages .citation").first).to_be_visible()
    assert len(answers) == 2
    assert not errors, errors


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=Path, default=Path("reports/runs/v25/app.html"))
    parser.add_argument("--executable", type=Path, help="Optional local Chromium executable")
    args = parser.parse_args()
    with sync_playwright() as runner:
        browser = runner.chromium.launch(executable_path=args.executable)
        try:
            verify(browser.new_page(service_workers="block", offline=True), args.page)
        finally:
            browser.close()
    print("Passed mocked remote consent and error handling")


if __name__ == "__main__":
    main()
