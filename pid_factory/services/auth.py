"""Authentication and authorization with JWT tokens and API key vault."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from cryptography.fernet import Fernet
from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import relationship

from pid_factory.services.database import Base, Database

# Password hashing
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# JWT settings
SECRET_KEY = "your-secret-key-change-in-production"  # Should be from env
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24  # 24 hours
REFRESH_TOKEN_EXPIRE_DAYS = 30

# API key encryption
ENCRYPTION_KEY = Fernet.generate_key()  # Should be from env
fernet = Fernet(ENCRYPTION_KEY)


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, autoincrement=True)
    email = Column(String, unique=True, nullable=False, index=True)
    username = Column(String, unique=True, nullable=False, index=True)
    hashed_password = Column(String, nullable=False)
    full_name = Column(String, nullable=True)
    is_active = Column(Integer, default=1)
    is_superuser = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))

    api_keys = relationship("APIKey", back_populates="user", cascade="all, delete-orphan")
    workspaces = relationship("WorkspaceMember", back_populates="user", cascade="all, delete-orphan")


class APIKey(Base):
    __tablename__ = "api_keys"
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    provider = Column(String, nullable=False)  # gemini, openai, openrouter
    key_name = Column(String, nullable=False)  # user-friendly name
    encrypted_key = Column(Text, nullable=False)  # Fernet encrypted
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    last_used_at = Column(DateTime(timezone=True), nullable=True)
    is_active = Column(Integer, default=1)

    user = relationship("User", back_populates="api_keys")

    __table_args__ = (UniqueConstraint("user_id", "provider", "key_name", name="uq_user_provider_keyname"),)


class Workspace(Base):
    __tablename__ = "workspaces"
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))

    members = relationship("WorkspaceMember", back_populates="workspace", cascade="all, delete-orphan")
    projects = relationship("Project", back_populates="workspace", cascade="all, delete-orphan")


class WorkspaceMember(Base):
    __tablename__ = "workspace_members"
    id = Column(Integer, primary_key=True, autoincrement=True)
    workspace_id = Column(Integer, ForeignKey("workspaces.id"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    role = Column(String, nullable=False, default="member")  # owner, admin, member, viewer
    joined_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))

    workspace = relationship("Workspace", back_populates="members")
    user = relationship("User", back_populates="workspaces")

    __table_args__ = (UniqueConstraint("workspace_id", "user_id", name="uq_workspace_user"),)


class Project(Base):
    __tablename__ = "projects"
    id = Column(Integer, primary_key=True, autoincrement=True)
    workspace_id = Column(Integer, ForeignKey("workspaces.id"), nullable=False, index=True)
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    batch_ids = Column(Text, nullable=True)  # JSON array of batch IDs
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))

    workspace = relationship("Workspace", back_populates="projects")


# Initialize tables
def init_auth_tables(engine):
    Base.metadata.create_all(engine, tables=[
        User.__table__,
        APIKey.__table__,
        Workspace.__table__,
        WorkspaceMember.__table__,
        Project.__table__,
    ])


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    return pwd_context.hash(password)


def create_access_token(data: dict, expires_delta: timedelta | None = None) -> str:
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(UTC) + expires_delta
    else:
        expire = datetime.now(UTC) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire, "type": "access"})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def create_refresh_token(data: dict) -> str:
    to_encode = data.copy()
    expire = datetime.now(UTC) + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
    to_encode.update({"exp": expire, "type": "refresh"})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> dict | None:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except JWTError:
        return None


def encrypt_api_key(key: str) -> str:
    return fernet.encrypt(key.encode()).decode()


def decrypt_api_key(encrypted_key: str) -> str:
    return fernet.decrypt(encrypted_key.encode()).decode()


class AuthService:
    """High-level authentication service."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def create_user(self, email: str, username: str, password: str, full_name: str | None = None) -> User:
        with self.db.session() as session:
            existing = session.query(User).filter(
                (User.email == email) | (User.username == username)
            ).first()
            if existing:
                raise ValueError("Email or username already exists")

            user = User(
                email=email,
                username=username,
                hashed_password=get_password_hash(password),
                full_name=full_name,
            )
            session.add(user)
            session.commit()
            session.refresh(user)
            return user

    def authenticate_user(self, username: str, password: str) -> User | None:
        with self.db.session() as session:
            user = session.query(User).filter(User.username == username).first()
            if not user or not user.is_active:
                return None
            if not verify_password(password, user.hashed_password):
                return None
            return user

    def get_user(self, user_id: int) -> User | None:
        with self.db.session() as session:
            return session.get(User, user_id)

    def get_user_by_username(self, username: str) -> User | None:
        with self.db.session() as session:
            return session.query(User).filter(User.username == username).first()

    def update_user(self, user_id: int, **kwargs) -> User | None:
        with self.db.session() as session:
            user = session.get(User, user_id)
            if not user:
                return None
            for key, value in kwargs.items():
                if hasattr(user, key) and key not in ("id", "hashed_password", "created_at"):
                    setattr(user, key, value)
            user.updated_at = datetime.now(UTC)
            session.commit()
            session.refresh(user)
            return user

    def change_password(self, user_id: int, old_password: str, new_password: str) -> bool:
        with self.db.session() as session:
            user = session.get(User, user_id)
            if not user or not verify_password(old_password, user.hashed_password):
                return False
            user.hashed_password = get_password_hash(new_password)
            session.commit()
            return True

    # --- API Key management ---

    def store_api_key(self, user_id: int, provider: str, key_name: str, key: str) -> APIKey:
        with self.db.session() as session:
            # Check if already exists
            existing = session.query(APIKey).filter(
                APIKey.user_id == user_id,
                APIKey.provider == provider,
                APIKey.key_name == key_name,
            ).first()
            if existing:
                existing.encrypted_key = encrypt_api_key(key)
                existing.is_active = 1
                session.commit()
                session.refresh(existing)
                return existing

            api_key = APIKey(
                user_id=user_id,
                provider=provider,
                key_name=key_name,
                encrypted_key=encrypt_api_key(key),
            )
            session.add(api_key)
            session.commit()
            session.refresh(api_key)
            return api_key

    def get_api_key(self, user_id: int, provider: str, key_name: str) -> str | None:
        with self.db.session() as session:
            api_key = session.query(APIKey).filter(
                APIKey.user_id == user_id,
                APIKey.provider == provider,
                APIKey.key_name == key_name,
                APIKey.is_active == 1,
            ).first()
            if not api_key:
                return None
            return decrypt_api_key(api_key.encrypted_key)

    def list_api_keys(self, user_id: int) -> list[APIKey]:
        with self.db.session() as session:
            return session.query(APIKey).filter(
                APIKey.user_id == user_id,
                APIKey.is_active == 1,
            ).all()

    def delete_api_key(self, user_id: int, provider: str, key_name: str) -> bool:
        with self.db.session() as session:
            api_key = session.query(APIKey).filter(
                APIKey.user_id == user_id,
                APIKey.provider == provider,
                APIKey.key_name == key_name,
            ).first()
            if not api_key:
                return False
            api_key.is_active = 0
            session.commit()
            return True

    # --- Workspace management ---

    def create_workspace(self, owner_id: int, name: str, description: str | None = None) -> Workspace:
        with self.db.session() as session:
            workspace = Workspace(
                name=name,
                description=description,
                owner_id=owner_id,
            )
            session.add(workspace)
            session.commit()
            session.refresh(workspace)

            # Add owner as member
            member = WorkspaceMember(
                workspace_id=workspace.id,
                user_id=owner_id,
                role="owner",
            )
            session.add(member)
            session.commit()
            return workspace

    def get_workspace(self, workspace_id: int) -> Workspace | None:
        with self.db.session() as session:
            return session.get(Workspace, workspace_id)

    def list_user_workspaces(self, user_id: int) -> list[Workspace]:
        with self.db.session() as session:
            return (
                session.query(Workspace)
                .join(WorkspaceMember, Workspace.id == WorkspaceMember.workspace_id)
                .filter(WorkspaceMember.user_id == user_id)
                .all()
            )

    def add_workspace_member(self, workspace_id: int, user_id: int, role: str = "member") -> WorkspaceMember:
        with self.db.session() as session:
            member = WorkspaceMember(
                workspace_id=workspace_id,
                user_id=user_id,
                role=role,
            )
            session.add(member)
            session.commit()
            session.refresh(member)
            return member

    def get_workspace_members(self, workspace_id: int) -> list[WorkspaceMember]:
        with self.db.session() as session:
            return session.query(WorkspaceMember).filter(
                WorkspaceMember.workspace_id == workspace_id
            ).all()

    def remove_workspace_member(self, workspace_id: int, user_id: int) -> bool:
        with self.db.session() as session:
            member = session.query(WorkspaceMember).filter(
                WorkspaceMember.workspace_id == workspace_id,
                WorkspaceMember.user_id == user_id,
            ).first()
            if not member:
                return False
            session.delete(member)
            session.commit()
            return True

    def update_member_role(self, workspace_id: int, user_id: int, role: str) -> WorkspaceMember | None:
        with self.db.session() as session:
            member = session.query(WorkspaceMember).filter(
                WorkspaceMember.workspace_id == workspace_id,
                WorkspaceMember.user_id == user_id,
            ).first()
            if not member:
                return None
            member.role = role
            session.commit()
            session.refresh(member)
            return member

    # --- Project management ---

    def create_project(self, workspace_id: int, name: str, description: str | None = None) -> Project:
        with self.db.session() as session:
            project = Project(
                workspace_id=workspace_id,
                name=name,
                description=description,
            )
            session.add(project)
            session.commit()
            session.refresh(project)
            return project

    def get_project(self, project_id: int) -> Project | None:
        with self.db.session() as session:
            return session.get(Project, project_id)

    def list_workspace_projects(self, workspace_id: int) -> list[Project]:
        with self.db.session() as session:
            return session.query(Project).filter(Project.workspace_id == workspace_id).all()

    def update_project_batches(self, project_id: int, batch_ids: list[str]) -> Project | None:
        with self.db.session() as session:
            project = session.get(Project, project_id)
            if not project:
                return None
            import json
            project.batch_ids = json.dumps(batch_ids)
            session.commit()
            session.refresh(project)
            return project