"""Module for managing and rendering prompt templates using Jinja2."""

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateNotFound


class PromptManager:
    """Class to manage and render prompt templates using Jinja2."""

    def __init__(self, templates_dir: str | Path | None = None):
        """Initialize the PromptManager with the directory of templates."""
        if templates_dir is None:
            templates_dir = Path(__file__).parent / "templates"
        else:
            templates_dir = Path(templates_dir)

        self.templates_dir = templates_dir
        self.env = Environment(
            loader=FileSystemLoader(str(templates_dir)), undefined=StrictUndefined
        )

    def load_prompt(self, template_name: str, **kwargs) -> str:
        """Load and render a prompt template with the given context."""
        try:
            template = self.env.get_template(template_name)
            return template.render(**kwargs)
        except TemplateNotFound:
            raise TemplateNotFound(
                f"Template '{template_name}' not found in {self.templates_dir}"
            )


prompt_manager = PromptManager()
