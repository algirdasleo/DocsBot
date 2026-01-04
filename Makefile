.PHONY: up down logs build

up:
	docker compose -f deployment/compose.yaml up

logs:
	docker compose -f deployment/compose.yaml logs -f

build:
	docker compose -f deployment/compose.yaml build

down:
	docker compose -f deployment/compose.yaml down
