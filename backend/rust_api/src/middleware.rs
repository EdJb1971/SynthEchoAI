use actix_web::{
    dev::{Service, ServiceFactory, ServiceRequest, ServiceResponse, Transform},
    Error, HttpResponse,
};
use futures::future::{ok, Ready};
use std::{
    cell::RefCell,
    rc::Rc,
    task::{Context, Poll},
};

pub struct ApiKeyAuthFactory {
    api_key: String,
}

impl ApiKeyAuthFactory {
    pub fn new(api_key: String) -> Self {
        ApiKeyAuthFactory { api_key }
    }
}

impl<S, B> Transform<S, ServiceRequest> for ApiKeyAuthFactory
where
    S: Service<ServiceRequest, Response = ServiceResponse<B>, Error = Error> + 'static,
    B: 'static,
{
    type Response = ServiceResponse<B>;
    type Error = Error;
    type InitError = ();
    type Transform = ApiKeyAuthService<S>;
    type Future = Ready<Result<Self::Transform, Self::InitError>>;

    fn new_transform(&self, service: S) -> Self::Future {
        ok(ApiKeyAuthService {
            service: Rc::new(RefCell::new(service)),
            api_key: self.api_key.clone(),
        })
    }
}

pub struct ApiKeyAuthService<S> {
    service: Rc<RefCell<S>>,
    api_key: String,
}

impl<S, B> Service<ServiceRequest> for ApiKeyAuthService<S>
where
    S: Service<ServiceRequest, Response = ServiceResponse<B>, Error = Error> + 'static,
    B: 'static,
{
    type Response = ServiceResponse<B>;
    type Error = Error;
    type Future = S::Future;

    fn poll_ready(&self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.service.poll_ready(cx)
    }

    fn call(&self, req: ServiceRequest) -> Self::Future {
        let headers = req.headers();
        let auth_header = headers.get("X-API-Key");

        let is_authorized = if let Some(header_value) = auth_header {
            header_value.to_str().unwrap_or("") == self.api_key
        } else {
            false
        };

        if is_authorized {
            self.service.call(req)
        } else {
            // Return an unauthorized response directly
            let (request, _payload) = req.into_parts();
            let response = HttpResponse::Unauthorized()
                .json(serde_json::json!({"error": "Unauthorized: Invalid or missing API Key"}))
                .into_response(&request);
            Box::pin(async { Ok(ServiceResponse::new(request, response)) })
        }
    }
}
