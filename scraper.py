from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse


def extract_internal_links(soup, base_url):
    links = set()
    domain = urlparse(base_url).netloc

    for a in soup.find_all("a", href=True):
        href = a["href"]

        if href.startswith("#") or href.startswith("javascript"):
            continue

        full_url = urljoin(base_url, href)
        parsed = urlparse(full_url)

        if parsed.scheme not in ["http", "https"]:
            continue

        if parsed.netloc != domain:
            continue

        links.add(full_url)

    return list(links)


def scrape_website(url):
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        try:
            page.goto(url, timeout=60000)
        except:
            browser.close()
            return [], []

        content = page.content()
        browser.close()

    soup = BeautifulSoup(content, "html.parser")

    # Remove noise
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    # Extract broad content (GENERAL, not narrow)
    texts = [
        t.get_text(strip=True)
        for t in soup.find_all(["p", "li", "h1", "h2", "h3", "span", "div"])
        if t.get_text(strip=True)
    ]

    links = extract_internal_links(soup, url)

    return texts, links