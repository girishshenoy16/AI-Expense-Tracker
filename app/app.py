from flask import Flask
from app.routes import register_routes


def create_app():

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static"
    )

    app.config["SECRET_KEY"] = "expense-tracker-ai"

    register_routes(app)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)