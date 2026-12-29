# Mnemosyne front-end versions

Each version has a git tag. The version number is shown next to the page title.

## v3.0 - Solar system (2026-12-29) - major

Tag: `frontend-v3.0`

- The graph is one solar system: the most connected memory in the centre, planets around it, moons around the planets
- Everything keeps orbiting, and slows down while you point at or select a node
- Springy physics: nodes fly out on load, trail when dragged, can be thrown, and swing back into orbit
- Flat nodes, no glow; names never cover each other
- Only the link to a node's own planet is drawn until you select it (Settings: Always show every link)
- A colour for every type, including types not seen before
- Reworked light theme

## v2.0 - Redesign (2026-12-29) - major

Tag: `frontend-v2.0`

- New layout with a search bar, type buttons, settings, a details panel and phone support
- Light and dark themes, keyboard movement
- Memory text is shown as plain text and can no longer run as HTML
- Force-directed graph with nodes sized by connections

## v1.0 - Original

Tag: `frontend-v1.0`

- Obsidian-style force-directed graph with two sidebars
- Inserts memory text as HTML, so prefer v2.0 or later

## Going back to an older version

This changes only the front end. The memories and the server stay as they are.

```
git checkout frontend-v2.0 -- frontend/index.html
git commit -m "revert(frontend): go back to v2.0"
git push
```
