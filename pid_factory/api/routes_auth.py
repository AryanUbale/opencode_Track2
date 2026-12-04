"""Authentication routes: login, register, tokens, API keys, workspaces."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, EmailStr, Field

from pid_factory.api.deps import get_app_settings
from pid_factory.core.config import Settings
from pid_factory.core.logging import get_logger
from pid_factory.schemas.task import ProviderName
from pid_factory.services.auth import (
    AuthService,
    create_access_token,
    create_refresh_token,
    decode_token,
)
from pid_factory.services.database import Database

logger = get_logger(__name__)

router = APIRouter(prefix="/api/auth", tags=["auth"])

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


# Request/Response models
class UserCreate(BaseModel):
    email: EmailStr
    username: str = Field(min_length=3, max_length=50, pattern=r"^[a-zA-Z0-9_-]+$")
    password: str = Field(min_length=8, max_length=128)
    full_name: str | None = Field(default=None, max_length=100)


class UserResponse(BaseModel):
    id: int
    email: str
    username: str
    full_name: str | None
    is_active: bool
    is_superuser: bool
    created_at: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class RefreshRequest(BaseModel):
    refresh_token: str


class APIKeyCreate(BaseModel):
    provider: ProviderName
    key_name: str = Field(min_length=1, max_length=50)
    key: str = Field(min_length=10, max_length=500)


class APIKeyResponse(BaseModel):
    id: int
    provider: str
    key_name: str
    created_at: str
    last_used_at: str | None
    is_active: bool


class WorkspaceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str | None = None


class WorkspaceResponse(BaseModel):
    id: int
    name: str
    description: str | None
    owner_id: int
    created_at: str


class WorkspaceMemberAdd(BaseModel):
    user_id: int
    role: str = Field(default="member", pattern=r"^(owner|admin|member|viewer)$")


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str | None = None


class ProjectResponse(BaseModel):
    id: int
    workspace_id: int
    name: str
    description: str | None
    batch_ids: list[str] | None
    created_at: str


# Dependency to get current user
async def get_current_user(request: Request, token: str = Depends(oauth2_scheme)) -> dict:
    settings = get_app_settings(request)
    payload = decode_token(token)
    if not payload or payload.get("type") != "access":
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(status_code=401, detail="Invalid token payload")

    db = Database(settings)
    with db.session() as session:
        from pid_factory.services.auth import User
        user = session.query(User).filter(User.id == user_id).first()
        if not user or not user.is_active:
            raise HTTPException(status_code=401, detail="User not found or inactive")
        return {"id": user.id, "username": user.username, "email": user.email, "is_superuser": bool(user.is_superuser)}


# --- Auth endpoints ---

@router.post("/register", response_model=UserResponse, status_code=201)
async def register(user_data: UserCreate, settings: Settings = Depends(get_app_settings)):
    db = Database(settings)
    auth = AuthService(db)
    try:
        user = auth.create_user(
            email=user_data.email,
            username=user_data.username,
            password=user_data.password,
            full_name=user_data.full_name,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return UserResponse(
        id=user.id,
        email=user.email,
        username=user.username,
        full_name=user.full_name,
        is_active=bool(user.is_active),
        is_superuser=bool(user.is_superuser),
        created_at=user.created_at.isoformat() if user.created_at else "",
    )


@router.post("/login", response_model=TokenResponse)
async def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
    settings: Settings = Depends(get_app_settings),
):
    db = Database(settings)
    auth = AuthService(db)
    user = auth.authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(status_code=401, detail="Incorrect username or password")

    access_token = create_access_token({"sub": user.id, "username": user.username})
    refresh_token = create_refresh_token({"sub": user.id, "username": user.username})
    return TokenResponse(access_token=access_token, refresh_token=refresh_token)


@router.post("/refresh", response_model=TokenResponse)
async def refresh_token(req: RefreshRequest, settings: Settings = Depends(get_app_settings)):
    payload = decode_token(req.refresh_token)
    if not payload or payload.get("type") != "refresh":
        raise HTTPException(status_code=401, detail="Invalid or expired refresh token")

    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(status_code=401, detail="Invalid token payload")

    db = Database(settings)
    with db.session() as session:
        from pid_factory.services.auth import User
        user = session.get(User, user_id)
        if not user or not user.is_active:
            raise HTTPException(status_code=401, detail="User not found or inactive")

    access_token = create_access_token({"sub": user.id, "username": user.username})
    new_refresh_token = create_refresh_token({"sub": user.id, "username": user.username})
    return TokenResponse(access_token=access_token, refresh_token=new_refresh_token)


@router.get("/me", response_model=UserResponse)
async def get_current_user_info(current_user: dict = Depends(get_current_user)):
    settings = get_app_settings(Request(scope={"type": "http"}))
    db = Database(settings)
    auth = AuthService(db)
    user = auth.get_user(current_user["id"])
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return UserResponse(
        id=user.id,
        email=user.email,
        username=user.username,
        full_name=user.full_name,
        is_active=bool(user.is_active),
        is_superuser=bool(user.is_superuser),
        created_at=user.created_at.isoformat() if user.created_at else "",
    )


# --- API Key management ---

@router.post("/api-keys", response_model=APIKeyResponse, status_code=201)
async def create_api_key(
    key_data: APIKeyCreate,
    current_user: dict = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
):
    db = Database(settings)
    auth = AuthService(db)
    try:
        api_key = auth.store_api_key(
            user_id=current_user["id"],
            provider=key_data.provider.value,
            key_name=key_data.key_name,
            key=key_data.key,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return APIKeyResponse(
        id=api_key.id,
        provider=api_key.provider,
        key_name=api_key.key_name,
        created_at=api_key.created_at.isoformat() if api_key.created_at else "",
        last_used_at=api_key.last_used_at.isoformat() if api_key.last_used_at else None,
        is_active=bool(api_key.is_active),
    )


@router.get("/api-keys", response_model=list[APIKeyResponse])
async def list_api_keys(
    current_user: dict = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
):
    db = Database(settings)
    auth = AuthService(db)
    keys = auth.list_api_keys(current_user["id"])
    return [
        APIKeyResponse(
            id=k.id,
            provider=k.provider,
            key_name=k.key_name,
            created_at=k.created_at.isoformat() if k.created_at else "",
            last_used_at=k.last_used_at.isoformat() if k.last_used_at else None,
            is_active=bool(k.is_active),
        )
        for k in keys
    ]


@router.delete("/api-keys/{provider}/{key_name}")
async def delete_api_key(
    provider: ProviderName,
    key_name: str,
    current_user: dict = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
):
    db = Database(settings)
    auth = AuthService(db)
    success = auth.delete_api_key(current_user["id"], provider.value, key_name)
    if not success:
        raise HTTPException(status_code=404, detail="API key not found")
    return {"message": "API key deleted"}


# --- Workspace management ---

@router.post("/workspaces", response_model=WorkspaceResponse, status_code=201)
async def create_workspace(
    ws_data: WorkspaceCreate,
    current_user: dict = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
):
    db = Database(settings)
    auth = AuthService(db)
    workspace = auth.create_workspace(current_user["id"], ws_data.name, ws_data.description)
    return WorkspaceResponse(
        id=workspace.id,
        name=workspace.name,
        description=workspace.description,
        owner_id=workspace.owner_id,
        created_at=workspace.created_at.isoformat() if workspace.created_at else "",
    )


@router.get("/workspaces", response_model=list[WorkspaceResponse])
async def list_workspaces(
    current_user: dict = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
):
    db = Database(settings)
    auth = AuthService(db)
    workspaces = auth.list_user_workspaces(current_user["id"])
    return [
        WorkspaceResponse(
            id=w.id,
            name=w.name,
            description=w.description,
            owner_id=w.owner_id,
            created_at=w.created_at.isoformat() if w.created_at else "",
        )
        for w in workspaces
    ]


@router.post("/workspaces/{workspace_id}/members", response_model=WorkspaceResponse, status_code=201)
async def add_workspace_member(
    workspace_id: int,
    member_data: WorkspaceMemberAdd,
    current_user: dict = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
):
    db = Database(settings)
    auth = AuthService(db)
    # Check if user is owner/admin of workspace
    workspace = auth.get_workspace(workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")
    if workspace.owner_id != current_user["id"]:
        raise HTTPException(status_code=403, detail="Only workspace owner can add members")

    auth.add_workspace_member(workspace_id, member_data.user_id, member_data.role)
    updated = auth.get_workspace(workspace_id)
    return WorkspaceResponse(
        id=updated.id,
        name=updated.name,
        description=updated.description,
        owner_id=updated.owner_id,
        created_at=updated.created_at.isoformat() if updated.created_at else "",
    )


@router.get("/workspaces/{workspace_id}/members")
async def list_workspace_members(
    workspace_id: int,
    current_user: dict = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
):
    db = Database(settings)
    auth = AuthService(db)
    workspace = auth.get_workspace(workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")
    # Check membership
    members = auth.get_workspace_members(workspace_id)
    member_ids = {m.user_id for m in members}
    if current_user["id"] not in member_ids and not current_user.get("is_superuser"):
        raise HTTPException(status_code=403, detail="Not a member of this workspace")
    return [{"user_id": m.user_id, "role": m.role, "joined_at": m.joined_at.isoformat() if m.joined_at else ""} for m in members]


# --- Project management ---

@router.post("/workspaces/{workspace_id}/projects", response_model=ProjectResponse, status_code=201)
async def create_project(
    workspace_id: int,
    project_data: ProjectCreate,
    current_user: dict = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
):
    db = Database(settings)
    auth = AuthService(db)
    workspace = auth.get_workspace(workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")
    # Check membership
    members = auth.get_workspace_members(workspace_id)
    member_ids = {m.user_id for m in members}
    if current_user["id"] not in member_ids and not current_user.get("is_superuser"):
        raise HTTPException(status_code=403, detail="Not a member of this workspace")

    project = auth.create_project(workspace_id, project_data.name, project_data.description)
    return ProjectResponse(
        id=project.id,
        workspace_id=project.workspace_id,
        name=project.name,
        description=project.description,
        batch_ids=[],
        created_at=project.created_at.isoformat() if project.created_at else "",
    )


@router.get("/workspaces/{workspace_id}/projects", response_model=list[ProjectResponse])
async def list_projects(
    workspace_id: int,
    current_user: dict = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
):
    db = Database(settings)
    auth = AuthService(db)
    workspace = auth.get_workspace(workspace_id)
    if not workspace:
        raise HTTPException(status_code=404, detail="Workspace not found")
    members = auth.get_workspace_members(workspace_id)
    member_ids = {m.user_id for m in members}
    if current_user["id"] not in member_ids and not current_user.get("is_superuser"):
        raise HTTPException(status_code=403, detail="Not a member of this workspace")

    projects = auth.list_workspace_projects(workspace_id)
    return [
        ProjectResponse(
            id=p.id,
            workspace_id=p.workspace_id,
            name=p.name,
            description=p.description,
            batch_ids=[],
            created_at=p.created_at.isoformat() if p.created_at else "",
        )
        for p in projects
    ]