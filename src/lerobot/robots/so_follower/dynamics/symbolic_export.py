#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Symbolic dynamics export helpers for SO follower robots."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .symbolic_dynamics import SymbolicDynamicsCompiler


@dataclass
class SymbolicDynamicsExportManifest:
    robot_type: str
    nq: int
    nv: int
    urdf_path: str | None
    exported_at_utc: str
    formats: list[str]
    function_names: list[str]
    robot_id: str | None = None
    friction_model: str | None = None
    dynamics_calibration_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "robot_type": self.robot_type,
            "nq": self.nq,
            "nv": self.nv,
            "urdf_path": self.urdf_path,
            "exported_at_utc": self.exported_at_utc,
            "formats": self.formats,
            "function_names": self.function_names,
            "robot_id": self.robot_id,
            "friction_model": self.friction_model,
            "dynamics_calibration_path": self.dynamics_calibration_path,
        }


class SymbolicDynamicsExporter:
    """Export CasADi-based symbolic dynamics artifacts for external tools."""

    def __init__(self, compiler: SymbolicDynamicsCompiler):
        self.compiler = compiler
        self._functions = None
        self._expressions = None

    @classmethod
    def from_compiler(cls, compiler: SymbolicDynamicsCompiler) -> "SymbolicDynamicsExporter":
        return cls(compiler)

    def _get_functions(self) -> dict[str, Any]:
        if self._functions is None:
            self._functions = self.compiler.get_raw_casadi_functions()
        return self._functions

    def _get_expressions(self) -> dict[str, Any]:
        if self._expressions is None:
            self._expressions = self.compiler.get_symbolic_expressions()
        return self._expressions

    def build_manifest(self, formats: list[str]) -> SymbolicDynamicsExportManifest:
        urdf_path = getattr(self.compiler, "urdf_path", None)

        return SymbolicDynamicsExportManifest(
            robot_type=getattr(self.compiler, "robot_type", "unknown"),
            nq=self.compiler.nq,
            nv=self.compiler.nv,
            urdf_path=urdf_path,
            exported_at_utc=datetime.now(timezone.utc).isoformat(),
            formats=formats,
            function_names=["M", "G", "C_dq", "B"],
            robot_id=getattr(self.compiler, "robot_id", None),
            friction_model=getattr(self.compiler, "friction_model", None),
            dynamics_calibration_path=getattr(self.compiler, "dynamics_calibration_path", None),
        )

    def export_casadi_serialized(self, output_dir: str | Path) -> Path:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        functions = self._get_functions()
        for name, function in functions.items():
            function.save(str(output_path / f"{name}.casadi"))

        manifest = self.build_manifest(["casadi"])
        (output_path / "manifest.json").write_text(json.dumps(manifest.to_dict(), indent=2))
        return output_path

    def export_c_code(self, output_dir: str | Path) -> Path:
        import casadi as ca

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        functions = self._get_functions()
        for name, function in functions.items():
            # casadi's Function.generate(fname) treats fname as the C *function name* and
            # rejects path separators (Function::check_name assertion). Use CodeGenerator
            # with a directory prefix so each {name}.c lands inside output_path.
            cg = ca.CodeGenerator(f"{name}.c")
            cg.add(function)
            cg.generate(str(output_path) + "/")

        manifest = self.build_manifest(["c"])
        (output_path / "manifest.json").write_text(json.dumps(manifest.to_dict(), indent=2))
        return output_path

    def export_expressions_json(self, output_dir: str | Path) -> Path:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        expressions = self._get_expressions()
        payload = {
            "manifest": self.build_manifest(["json"]).to_dict(),
            "expressions": {name: str(expression) for name, expression in expressions.items()},
        }
        (output_path / "expressions.json").write_text(json.dumps(payload, indent=2))
        return output_path

    def export_all(self, output_dir: str | Path) -> Path:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        self.export_casadi_serialized(output_path / "casadi")
        self.export_c_code(output_path / "c")
        self.export_expressions_json(output_path / "json")

        manifest = self.build_manifest(["casadi", "c", "json"])
        (output_path / "manifest.json").write_text(json.dumps(manifest.to_dict(), indent=2))
        return output_path