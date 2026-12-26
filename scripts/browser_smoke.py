"""Real Chromium smoke test for the local application (optional Playwright)."""
import os
from playwright.sync_api import sync_playwright

url=os.environ.get("RECOMMENDA_URL","http://127.0.0.1:8765")
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=os.environ.get('RECOMMENDA_CHROMIUM') or None)
    page=browser.new_page(viewport={"width":1440,"height":900})
    errors=[]
    page.on("pageerror",lambda exc:errors.append(str(exc)))
    page.goto(url)
    page.wait_for_selector("#rec-grid .product")
    assert page.locator("#rec-grid .product").count()==12
    assert page.locator("#hero-products").text_content() != "—"
    page.screenshot(path="artifacts/discover-desktop.png",full_page=False)
    page.locator("#theme-toggle").click()
    assert page.locator("html").get_attribute("data-theme")=="dark"
    page.screenshot(path="artifacts/discover-dark.png",full_page=False)
    page.locator("#theme-toggle").click()
    page.locator("#rec-grid .product-name").first.click()
    assert page.locator("#product-dialog").is_visible()
    assert page.locator("#detail-title").text_content()
    page.locator("#close-detail").click()
    assert not page.locator("#product-dialog").is_visible()
    assert page.locator("#profile option").nth(1).text_content().startswith("Shopper 01")
    page.locator("#profile").select_option(index=1)
    page.wait_for_function("document.getElementById('profile-detail').textContent.includes('Historical dataset shopper')")
    assert "positive signal" in page.locator("#profile-detail").text_content()
    page.locator("#profile").select_option("guest")
    page.wait_for_function("document.getElementById('metric-history').textContent === '0'")
    with page.expect_response(lambda r:"/api/feedback" in r.url and r.request.method=="POST"):
        page.locator("#rec-grid .action.like").first.click()
    page.wait_for_function("document.getElementById('metric-history').textContent === '1'")
    with page.expect_response(lambda r:"/api/catalog?" in r.url):
        page.get_by_role("button",name="Catalog",exact=True).click()
    page.wait_for_selector("#catalog-grid .product")
    page.locator("#query").fill("headphones")
    with page.expect_response(lambda r:"q=headphones" in r.url):
        page.get_by_role("button",name="Search",exact=True).click()
    page.wait_for_function("document.querySelectorAll('#catalog-grid .product').length > 0 && document.querySelector('#catalog-grid .product-name').textContent.toLowerCase().includes('headphones')")
    page.screenshot(path="artifacts/catalog-desktop.png",full_page=False)
    page.locator("#reset-filters").click()
    page.wait_for_function("document.getElementById('query').value === ''")
    with page.expect_response(lambda r:"/api/benchmark" in r.url):
        page.get_by_role("button",name="Model lab").click()
    page.wait_for_selector("#bars .bar-row")
    assert page.locator("#results tr").count()==6
    assert page.locator("#segment-detail").text_content()
    assert page.locator("#ranking-outcome strong").count()==2
    page.screenshot(path="artifacts/model-lab-desktop.png",full_page=True)
    page.set_viewport_size({"width":390,"height":844})
    page.screenshot(path="artifacts/model-lab-mobile.png",full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "Mobile model lab horizontal overflow"
    page.get_by_role("button",name="Discover",exact=True).click()
    page.wait_for_selector("#rec-grid .product")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "Mobile discover horizontal overflow"
    page.screenshot(path="artifacts/discover-mobile.png",full_page=False)
    assert not errors,errors
    print("Browser smoke passed: recommendation, persisted like, catalog search, model lab, mobile layout.")
    browser.close()
