FROM node:20-alpine AS build
WORKDIR /app
COPY package*.json ./
RUN npm install
COPY . .
RUN npm run build

FROM nginx:alpine
COPY --from=build /app/build /usr/share/nginx/html

# Reads BACKEND_URL from Kubernetes/Docker env and writes it to config.js on boot
CMD ["/bin/sh", "-c", "echo \"window.ENV = { API_URL: '${BACKEND_URL:-DYNAMIC}' };\" > /usr/share/nginx/html/config.js && exec nginx -g 'daemon off;'"]

