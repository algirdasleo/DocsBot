.PHONY: up down logs build

up:
	cd deployment && docker compose up

logs:
	cd deployment && docker compose logs -f

build:
	cd deployment && docker compose build

down:
	cd deployment && docker compose down
