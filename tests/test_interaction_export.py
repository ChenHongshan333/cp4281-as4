"""Standalone inference export: AST identity, prediction equality and guards."""

from dataclasses import replace
import ast
import importlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

from learned_sim.interaction import InteractionModel,InteractionConfig,save_model,load_predictor
from rigid_sim.paths import TEMP_DIR
from scripts.package_interaction_submission import package,source_files,definitions,SOURCE
from tests.test_predict import batch_fixture


class InteractionExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        TEMP_DIR.mkdir(exist_ok=True)

    def test_export_ast_identity_and_inference_only_imports(self):
        files=source_files()
        model=ast.parse(files['model.py'])
        expected=definitions(SOURCE/'model.py',('MAX_OBJECTS','MAX_STATIC','BODY_FEATURES','encode_scene'))
        expected+=definitions(SOURCE/'interaction.py',('InteractionConfig','mlp','rotate','InteractionModel'))
        actual=[n for n in model.body if isinstance(n,(ast.FunctionDef,ast.ClassDef,ast.Assign))]
        self.assertEqual([ast.dump(n,include_attributes=False) for n in expected],
                         [ast.dump(n,include_attributes=False) for n in actual])
        simulator=definitions(SOURCE/'interaction.py',('InteractionSimulator',))[0]
        simulator.name='Simulator'
        predict=ast.parse(files['predict.py'])
        classes=[n for n in predict.body if isinstance(n,ast.ClassDef)]
        self.assertEqual(len(classes),1)
        self.assertEqual(ast.dump(simulator,include_attributes=False),ast.dump(classes[0],include_attributes=False))
        for code in (files['model.py'],files['predict.py']):
            tree=ast.parse(code)
            imports={n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}
            self.assertFalse({'learned_sim','rigid_sim','training_control','predict'}&imports)

    def test_real_neural_roundtrip_package_import_and_ignored_future_fields(self):
        with tempfile.TemporaryDirectory(dir=TEMP_DIR) as folder:
            root=Path(folder)
            save_model(InteractionModel(),root/'weights')
            destination=package(root/'weights',root/'standalone')
            self.assertEqual({p.name for p in destination.iterdir()},
                             {'predict.py','model.py','model.pt','attachments.py','contact_features.py','__init__.py','requirements.txt'})
            name='_exported_interaction_test'
            spec=importlib.util.spec_from_file_location(name,destination/'__init__.py',submodule_search_locations=[str(destination)])
            module=importlib.util.module_from_spec(spec);sys.modules[name]=module
            try:
                spec.loader.exec_module(module)
                exported=importlib.import_module(name+'.predict').Simulator(str(destination),'cpu')
                reference=load_predictor(root/'weights','cpu')
                batch=batch_fixture(history=4)
                expected=reference.step(batch)
                torch.testing.assert_close(exported.step(batch),expected,rtol=0,atol=0)
                self.assertEqual(exported.history,4)
                dirty=batch['history'].clone();dirty[~batch['mask']]=float('nan')
                torch.testing.assert_close(exported.step({**batch,'history':dirty}),expected,rtol=0,atol=0)
                scenes=[]
                for scene in batch['scenes']:
                    pose=scene.pose0.copy();pose[scene.dynamic]=1e6
                    scenes.append(replace(scene,pose0=pose,vel0=np.full_like(scene.vel0,np.nan),
                                          traj=np.full((len(scene.dynamic),300,3),np.nan),seed=(999,999),qa={'ignored':float('nan')}))
                torch.testing.assert_close(exported.step({**batch,'scenes':scenes}),expected,rtol=0,atol=0)
            finally:
                for key in list(sys.modules):
                    if key==name or key.startswith(name+'.'):del sys.modules[key]

    def test_existing_missing_and_wrong_history_guards(self):
        with tempfile.TemporaryDirectory(dir=TEMP_DIR) as folder:
            root=Path(folder);existing=root/'existing';existing.mkdir();(existing/'keep.txt').write_text('keep')
            with self.assertRaises(FileExistsError):package(root/'missing',existing)
            self.assertEqual((existing/'keep.txt').read_text(),'keep')
            with self.assertRaises(FileNotFoundError):package(root/'missing',root/'not_created')
            self.assertFalse((root/'not_created').exists())
            save_model(InteractionModel(InteractionConfig(history=2)),root/'h2')
            with self.assertRaises(ValueError):package(root/'h2',root/'wrong_history')
            self.assertFalse((root/'wrong_history').exists())


if __name__=='__main__':
    unittest.main()
