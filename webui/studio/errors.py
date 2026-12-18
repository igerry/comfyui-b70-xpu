"""Messages meant for the page. The code picks the text in the page's language (static/i18n.js); str() is the Chinese
text, which is also what older pages and the logs show."""


class StudioError(RuntimeError):
    def __init__(self, code, message, **params):
        super().__init__(message)
        self.code = code
        self.params = params
