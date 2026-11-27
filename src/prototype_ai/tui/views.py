"""Layar dan widget utama TUI."""

from __future__ import annotations

from typing import ClassVar

from rich.console import Group
from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widget import Widget
from textual.widgets import (
    Button,
    ContentSwitcher,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    Static,
    TabbedContent,
    TabPane,
)

from ..catalog.methods import all_methods, validate_methods
from ..catalog.projects import all_projects, projects_by_category, validate_catalog
from ..data.loader import check_datasets
from ..data.registry import all_datasets
from ..methods import get_method_module
from .demo_screen import DemoScreen
from .forms import method_forms, project_form
from .render import (
    about_content,
    dataset_detail,
    home_content,
    method_content,
    method_demo_intro,
    project_dataset,
    project_methods,
    project_relationships,
    project_summary,
    rich_table,
)


def _section_header(text: str) -> Static:
    return Static(text, classes="section-title")


class HomeView(VerticalScroll):
    def compose(self) -> ComposeResult:
        yield Static(home_content(), id="home-content")


class ProjectsView(Widget):
    def __init__(self) -> None:
        super().__init__(id="view-projects")
        self.current_project: dict | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="projects-layout"):
            with Vertical(id="project-list-pane"):
                yield Static("PROJECT CATALOG", classes="pane-title")
                yield Input(placeholder="Cari proyek...", id="project-search")
                yield ListView(id="project-list")
            with Vertical(id="project-detail-pane"):
                yield Static("Pilih proyek", id="project-title")
                with TabbedContent(initial="project-tab-summary", id="project-tabs"):
                    with TabPane("Ringkasan", id="project-tab-summary"):
                        yield VerticalScroll(Static(id="project-summary"))
                    with TabPane("Metode", id="project-tab-methods"):
                        yield VerticalScroll(Static(id="project-methods"))
                    with TabPane("Hubungan", id="project-tab-relations"):
                        yield VerticalScroll(Static(id="project-relations"))
                    with TabPane("Dataset", id="project-tab-dataset"):
                        yield VerticalScroll(Static(id="project-dataset"))
                    with (
                        TabPane("Demo", id="project-tab-demo"),
                        VerticalScroll(),
                        Vertical(classes="demo-tab"),
                    ):
                            yield Static(
                                "Jalankan demonstrasi proyek dengan form parameter.",
                                id="project-demo-desc",
                            )
                            yield Button(
                                "Buka Form Demo",
                                id="open-project-demo",
                                variant="primary",
                            )

    async def on_mount(self) -> None:
        await self._populate("")

    async def _populate(self, query: str) -> None:
        list_view = self.query_one("#project-list", ListView)
        await list_view.clear()
        query = query.strip().lower()
        grouped = projects_by_category()
        items: list[ListItem] = []
        first_index: int | None = None
        first_project: dict | None = None
        for category, projects in grouped.items():
            matches = [
                project
                for project in projects
                if not query
                or query in project["name"].lower()
                or query in project["summary"].lower()
                or query in category.lower()
            ]
            if not matches:
                continue
            items.append(
                ListItem(
                    Label(category.upper(), classes="category-label"),
                    disabled=True,
                    classes="category-item",
                )
            )
            for project in matches:
                if first_project is None:
                    first_index = len(items)
                    first_project = project
                items.append(
                    ListItem(
                        Label(project["name"], classes="project-name"),
                        Label(f"{project['number']:02d} · {project['category']}", classes="item-sub"),
                        id=f"project-{project['number']}",
                    )
                )
        if not items:
            self.query_one("#project-title", Static).update(
                Text("Tidak ada proyek yang cocok.", style="italic")
            )
            return
        await list_view.extend(items)
        if first_index is not None:
            list_view.index = first_index
        if first_project:
            self.current_project = first_project
            self._show_project(first_project)

    def _show_project(self, project: dict) -> None:
        self.current_project = project
        title = Text()
        title.append(f"{project['number']:02d}. {project['name']}\n", style="bold cyan")
        title.append(f"{project['category']} · {project['summary']}", style="")
        self.query_one("#project-title", Static).update(title)
        self.query_one("#project-summary", Static).update(project_summary(project))
        self.query_one("#project-methods", Static).update(project_methods(project))
        self.query_one("#project-relations", Static).update(project_relationships(project))
        self.query_one("#project-dataset", Static).update(project_dataset(project))
        form = project_form(project["id"])
        self.query_one("#project-demo-desc", Static).update(
            Text(form.description, style="")
        )

    async def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "project-search":
            await self._populate(event.value)

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id != "project-list":
            return
        item_id = event.item.id or ""
        if not item_id.startswith("project-"):
            return
        number = int(item_id.split("-", 1)[1])
        for project in all_projects():
            if project["number"] == number:
                self._show_project(project)
                return

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "open-project-demo" and self.current_project:
            self.app.push_screen(DemoScreen(project_form(self.current_project["id"])))


class MethodsView(Widget):
    def __init__(self) -> None:
        super().__init__(id="view-methods")
        self.current_method: str | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="methods-layout"):
            with Vertical(id="method-list-pane"):
                yield Static("AI METHOD LIBRARY", classes="pane-title")
                yield Input(placeholder="Cari metode...", id="method-search")
                yield ListView(id="method-list")
            with Vertical(id="method-detail-pane"):
                yield Static("Pilih metode", id="method-title")
                with TabbedContent(initial="method-tab-definition", id="method-tabs"):
                    with TabPane("Pengertian", id="method-tab-definition"):
                        yield VerticalScroll(Static(id="method-definition"))
                    with TabPane("Istilah", id="method-tab-problems"):
                        yield VerticalScroll(Static(id="method-problems"))
                    with TabPane("Cara Kerja", id="method-tab-how"):
                        yield VerticalScroll(Static(id="method-how"))
                    with TabPane("Trade-off", id="method-tab-tradeoffs"):
                        yield VerticalScroll(Static(id="method-tradeoffs"))
                    with TabPane("Proses Internal", id="method-tab-internal"):
                        yield VerticalScroll(Static(id="method-internal"))
                    with (
                        TabPane("Demo", id="method-tab-demo"),
                        VerticalScroll(),
                        Vertical(classes="demo-tab"),
                    ):
                            yield Static(id="method-demo-intro")
                            with Vertical(id="method-demo-buttons"):
                                for method in all_methods():
                                    for form in method_forms(method["id"]):
                                        yield Button(
                                            form.title,
                                            id=f"open-method-{form.id}",
                                            variant="primary",
                                        )

    async def on_mount(self) -> None:
        await self._populate("")

    async def _populate(self, query: str) -> None:
        list_view = self.query_one("#method-list", ListView)
        await list_view.clear()
        query = query.strip().lower()
        methods = [
            method
            for method in all_methods()
            if not query
            or query in method["name"].lower()
            or query in method["summary"].lower()
        ]
        if not methods:
            self.query_one("#method-title", Static).update(
                Text("Tidak ada metode yang cocok.", style="italic")
            )
            return
        items = [
            ListItem(
                Label(method["name"], classes="method-name"),
                Label(method["summary"], classes="item-sub"),
                id=f"method-{method['id']}",
                classes="method-item",
            )
            for method in methods
        ]
        await list_view.extend(items)
        list_view.index = 0
        self.current_method = methods[0]["id"]
        self._show_method(methods[0]["id"])

    def _show_method(self, method_id: str) -> None:
        self.current_method = method_id
        module = get_method_module(method_id)
        title = Text()
        title.append(module.NAME, style="bold cyan")
        title.append("\n" + module.SUMMARY)
        self.query_one("#method-title", Static).update(title)
        self.query_one("#method-definition", Static).update(
            method_content(method_id, "definition")
        )
        self.query_one("#method-problems", Static).update(
            method_content(method_id, "problems")
        )
        self.query_one("#method-how", Static).update(method_content(method_id, "how"))
        self.query_one("#method-tradeoffs", Static).update(
            method_content(method_id, "tradeoffs")
        )
        self.query_one("#method-internal", Static).update(
            method_content(method_id, "internal")
        )
        self.query_one("#method-demo-intro", Static).update(method_demo_intro(method_id))
        visible_forms = {form.id for form in method_forms(method_id)}
        for button in self.query("#method-demo-buttons Button"):
            if button.id:
                button.display = button.id.removeprefix("open-method-") in visible_forms

    async def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "method-search":
            await self._populate(event.value)

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id != "method-list":
            return
        item_id = event.item.id or ""
        if item_id.startswith("method-"):
            self._show_method(item_id.removeprefix("method-"))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if button_id.startswith("open-method-"):
            form_id = button_id.removeprefix("open-method-")
            for form in method_forms(self.current_method or ""):
                if form.id == form_id:
                    self.app.push_screen(DemoScreen(form))
                    return


class DatasetsView(Widget):
    def __init__(self) -> None:
        super().__init__(id="view-datasets")
        self.current_dataset: dict | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="datasets-layout"):
            with Vertical(id="dataset-list-pane"):
                yield Static("DATASET EXPLORER", classes="pane-title")
                yield Input(placeholder="Cari dataset...", id="dataset-search")
                yield ListView(id="dataset-list")
            with Vertical(id="dataset-detail-pane"):
                yield Static("Pilih dataset", id="dataset-title")
                with VerticalScroll():
                    yield Static(id="dataset-detail")
        yield Static(
            "Dataset bersifat sintetis dan berada di folder datasets/ pada repositori.",
            classes="footnote",
        )

    async def on_mount(self) -> None:
        await self._populate("")

    async def _populate(self, query: str) -> None:
        list_view = self.query_one("#dataset-list", ListView)
        await list_view.clear()
        query = query.strip().lower()
        datasets = [
            dataset
            for dataset in all_datasets()
            if not query
            or query in dataset["title"].lower()
            or query in dataset["path"].lower()
            or query in dataset["description"].lower()
        ]
        if not datasets:
            self.query_one("#dataset-title", Static).update(
                Text("Tidak ada dataset yang cocok.", style="italic")
            )
            return
        items = [
            ListItem(
                Label(dataset["title"], classes="dataset-name"),
                Label(dataset["path"], classes="item-sub"),
                id=f"dataset-{dataset['id']}",
                classes="dataset-item",
            )
            for dataset in datasets
        ]
        await list_view.extend(items)
        list_view.index = 0
        self.current_dataset = datasets[0]
        self._show_dataset(datasets[0])

    def _show_dataset(self, dataset: dict) -> None:
        self.current_dataset = dataset
        title = Text()
        title.append(dataset["title"], style="bold cyan")
        title.append(f"\n{dataset['category']}")
        self.query_one("#dataset-title", Static).update(title)
        self.query_one("#dataset-detail", Static).update(dataset_detail(dataset))

    async def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "dataset-search":
            await self._populate(event.value)

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id != "dataset-list":
            return
        item_id = event.item.id or ""
        if not item_id.startswith("dataset-"):
            return
        dataset_id = item_id.removeprefix("dataset-")
        for dataset in all_datasets():
            if dataset["id"] == dataset_id:
                self._show_dataset(dataset)
                return


class AboutView(VerticalScroll):
    def compose(self) -> ComposeResult:
        problems = validate_catalog() + validate_methods() + check_datasets()
        yield Static(about_content(problems), id="about-content")


class MainScreen(Screen):
    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("q", "quit_app", "Keluar"),
        ("t", "toggle_theme", "Tema"),
        ("?", "help", "Bantuan"),
        ("/", "focus_search", "Cari"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="app-body"):
            with Vertical(id="sidebar"):
                yield Static("PROTOTYPE-AI", id="brand")
                yield Static("AI EXPLORER", id="brand-sub")
                yield ListView(
                    ListItem(Label("Home"), id="nav-home"),
                    ListItem(Label("Projects"), id="nav-projects"),
                    ListItem(Label("Methods"), id="nav-methods"),
                    ListItem(Label("Datasets"), id="nav-datasets"),
                    ListItem(Label("About"), id="nav-about"),
                    id="nav-list",
                )
                yield Static(
                    "Enter  Buka\n/      Cari\n?      Bantuan\nq      Keluar",
                    id="sidebar-help",
                )
            with ContentSwitcher(initial="view-home", id="content"):
                yield HomeView(id="view-home")
                yield ProjectsView()
                yield MethodsView()
                yield DatasetsView()
                yield AboutView(id="view-about")
        yield Footer()

    def on_mount(self) -> None:
        self.app.title = "Prototype-AI"
        self.app.sub_title = "AI Project Explorer & Learning Library"

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id != "nav-list":
            return
        item_id = event.item.id or ""
        view = {
            "nav-home": "view-home",
            "nav-projects": "view-projects",
            "nav-methods": "view-methods",
            "nav-datasets": "view-datasets",
            "nav-about": "view-about",
        }.get(item_id)
        if view:
            self.query_one("#content", ContentSwitcher).current = view

    def action_quit_app(self) -> None:
        self.app.exit()

    def action_focus_search(self) -> None:
        current = self.query_one("#content", ContentSwitcher).current
        target = {
            "view-projects": "#project-search",
            "view-methods": "#method-search",
            "view-datasets": "#dataset-search",
        }.get(current)
        if target:
            self.query_one(target, Input).focus()

    def action_toggle_theme(self) -> None:
        self.app.theme = (
            "textual-light" if self.app.theme == "textual-dark" else "textual-dark"
        )

    def action_help(self) -> None:
        self.app.push_screen(HelpScreen())


class HelpScreen(Screen):
    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("escape", "close", "Tutup"),
        ("q", "close", "Tutup"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with VerticalScroll(id="help-body"):
            yield Static(
                Group(
                    Text("Bantuan Prototype-AI", style="bold cyan"),
                    rich_table(
                        ["Tombol", "Fungsi"],
                        [
                            ["↑ / ↓ / j / k", "Berpindah item pada daftar"],
                            ["Enter", "Membuka item atau tab"],
                            ["Tab / Shift+Tab", "Berpindah fokus"],
                            ["/", "Fokus ke kolom pencarian di layar aktif"],
                            ["Ctrl+R", "Menjalankan demo pada layar demo"],
                            ["t", "Mengganti tema terang/gelap"],
                            ["?", "Membuka bantuan ini"],
                            ["Esc / q", "Kembali atau menutup layar"],
                        ],
                    ),
                    Text(""),
                    Text(
                        "Di dalam demo, isi form di panel kiri lalu tekan Jalankan. "
                        "Output muncul inline di panel kanan dan dapat di-scroll.",
                    ),
                ),
                id="help-content",
            )
        yield Footer()

    def action_close(self) -> None:
        self.app.pop_screen()
